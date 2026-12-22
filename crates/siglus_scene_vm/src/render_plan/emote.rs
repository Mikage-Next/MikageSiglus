//! E-mote object composition for the renderers without storage buffers in
//! vertex shaders: the meshes of an E-mote draw list become draws (vertices,
//! texture, native blend mode and the stencil masks that clip them) into the
//! object's render target.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use mikage_motion::{FramePlan, Mesh, Op, corner_color};

use crate::emote::atlases;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct EmoteVertex {
    pub(crate) clip_position: [f32; 2],
    pub(crate) model_position: [f32; 2],
    pub(crate) texcoord: [f32; 2],
    pub(crate) color: [f32; 4],
    pub(crate) blend_mode: f32,
    pub(crate) clip_rect: [f32; 4],
    pub(crate) wipe: [f32; 3],
}

/// Position of a draw's texture in `emote::atlases`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EmoteTexture(pub(crate) u32);

/// One sprite of an E-mote scene.
#[derive(Debug)]
pub(crate) struct EmoteDraw {
    pub(crate) texture: EmoteTexture,
    pub(crate) vertices: Vec<EmoteVertex>,
    /// Native blend mode 0..=5 (see `native_blend_index`).
    pub(crate) blend_index: usize,
    /// Masks drawn into the stencil before the sprite; empty for none.
    pub(crate) stencil_groups: Vec<EmoteStencilGroup>,
    pub(crate) stencil_initial_reference: u32,
    pub(crate) stencil_final_reference: u32,
}

/// Masks of one stencil phase: 1 increments inside, 2 decrements.
#[derive(Debug)]
pub(crate) struct EmoteStencilGroup {
    pub(crate) phase: u32,
    pub(crate) sources: Vec<EmoteStencilSource>,
}

#[derive(Debug)]
pub(crate) struct EmoteStencilSource {
    pub(crate) texture: EmoteTexture,
    pub(crate) vertices: Vec<EmoteVertex>,
}

pub(crate) fn native_blend_index(blend_mode: u32) -> usize {
    match blend_mode & 0xFF0F {
        0..=5 => (blend_mode & 0xFF0F) as usize,
        _ => 0,
    }
}

/// The draws that render `plan` into its object target, in order.
pub(crate) fn plan_emote_draws(plan: &FramePlan) -> Vec<EmoteDraw> {
    let mut members = vec![Vec::new(); plan.mask_count as usize];
    for op in &plan.ops {
        if let Op::DrawMask { mask, mesh } = *op {
            members[mask as usize].push(&plan.meshes[mesh as usize]);
        }
    }
    let planner = Planner {
        plan,
        members,
        textures: plan
            .atlases
            .iter()
            .map(|used| atlases(&plan.model).position(|atlas| Arc::ptr_eq(atlas, used)))
            .map(|index| EmoteTexture(index.unwrap_or(0) as u32))
            .collect(),
    };
    plan.colored()
        .filter(|mesh| mesh.opacity > 0.0)
        .map(|mesh| {
            let mut stencil_groups = Vec::new();
            planner.stencil(mesh, &mut stencil_groups);
            stencil_groups.sort_by_key(|group| group.phase);
            let inside = stencil_groups.iter().filter(|g| g.phase == 1).count();
            let initial = u32::from(inside < stencil_groups.len());
            EmoteDraw {
                texture: planner.textures[mesh.atlas as usize],
                vertices: planner.vertices(mesh),
                blend_index: native_blend_index(mesh.blend_mode),
                stencil_groups,
                stencil_initial_reference: initial,
                stencil_final_reference: (initial + inside as u32).min(255),
            }
        })
        .collect()
}

struct Planner<'a> {
    plan: &'a FramePlan,
    /// The meshes drawn into each mask.
    members: Vec<Vec<&'a Mesh>>,
    textures: Vec<EmoteTexture>,
}

impl Planner<'_> {
    /// The masks of `mesh`, after those which clip its masks.
    fn stencil(&self, mesh: &Mesh, groups: &mut Vec<EmoteStencilGroup>) {
        for clip in &mesh.clips {
            let members = &self.members[clip.mask as usize];
            if let Some(first) = members.first() {
                self.stencil(first, groups);
            }
            groups.push(EmoteStencilGroup {
                phase: if clip.outside { 2 } else { 1 },
                sources: members
                    .iter()
                    .map(|mask| EmoteStencilSource {
                        texture: self.textures[mask.atlas as usize],
                        vertices: self.vertices(mask),
                    })
                    .collect(),
            });
        }
    }

    fn vertices(&self, mesh: &Mesh) -> Vec<EmoteVertex> {
        let plan = self.plan;
        let atlas = &plan.atlases[mesh.atlas as usize];
        // The shader doubles colours for the bit 0x10 and then clamps.
        let bright = mesh.gain[..3].iter().any(|&gain| gain > 1.0);
        let uniform: [f32; 4] = std::array::from_fn(|channel| match channel {
            3 => (mesh.gain[3] * mesh.opacity) as f32,
            _ if bright => mesh.gain[channel] as f32 * 0.5,
            _ => mesh.gain[channel] as f32,
        });
        let blend_mode = mesh.blend_mode | if bright { 0x10 } else { 0 };
        let at = |start: u32, size: u32, t: f64, whole: u32| {
            ((f64::from(start) + f64::from(size) * t) / f64::from(whole)) as f32
        };
        let points = plan.tessellate(mesh);
        let vertex = |x: u32, y: u32| {
            let point = points[(y * (mesh.grid.x + 1) + x) as usize];
            let mut color = uniform;
            if let Some(corners) = &mesh.corner_colors {
                let corner = corner_color(corners, mesh.grid, x, y);
                for (value, factor) in color.iter_mut().zip(corner) {
                    *value *= f32::from(factor) / 255.0;
                }
            }
            EmoteVertex {
                clip_position: [
                    (2.0 * point.x / f64::from(plan.width) - 1.0) as f32,
                    (1.0 - 2.0 * point.y / f64::from(plan.height)) as f32,
                ],
                model_position: [point.x as f32, point.y as f32],
                texcoord: [
                    at(mesh.left, mesh.width, point.u, atlas.width),
                    at(mesh.top, mesh.height, point.v, atlas.height),
                ],
                color,
                blend_mode: blend_mode as f32,
                clip_rect: [-1.0e30, -1.0e30, 1.0e30, 1.0e30],
                wipe: [1.0, 0.0, 0.0],
            }
        };
        let mut vertices = Vec::with_capacity((mesh.grid.x * mesh.grid.y * 6) as usize);
        for y in 0..mesh.grid.y {
            for x in 0..mesh.grid.x {
                let (tl, tr) = (vertex(x, y), vertex(x + 1, y));
                let (bl, br) = (vertex(x, y + 1), vertex(x + 1, y + 1));
                vertices.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
            }
        }
        vertices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mikage_motion::{Affine, Atlas, Bounds, Clip, MeshGrid, Model, Texture};

    #[test]
    fn a_masked_mesh_becomes_a_stencil_draw() {
        let texture = Arc::new(Texture {
            width: 8,
            height: 8,
            ..Texture::default()
        });
        let atlas = Atlas {
            texture: texture.clone(),
            icons: Default::default(),
        };
        let file = Model {
            sources: [("tex".to_owned(), atlas)].into(),
            ..Model::default()
        };
        let other = Model {
            sources: [("tex".to_owned(), Atlas::default())].into(),
            ..Model::default()
        };
        let model = Arc::new(Model {
            archives: vec![Arc::new(other), Arc::new(file)],
            ..Model::default()
        });
        let affine = |tx: f64| Affine {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx,
            ty: tx,
        };
        let mesh = Mesh {
            atlas: 0,
            left: 4,
            top: 0,
            width: 4,
            height: 8,
            grid: MeshGrid { x: 1, y: 1 },
            transform: affine(0.0),
            bounds: Bounds {
                width: 50.0,
                height: 50.0,
                origin_x: 0.0,
                origin_y: 0.0,
            },
            patch: None,
            chain: Vec::new(),
            offset: [0.0; 2],
            blend_mode: 1,
            gain: [2.0, 1.0, 1.0, 1.0],
            grayscale: 0.0,
            opacity: 0.5,
            clips: vec![Clip {
                mask: 0,
                outside: false,
            }],
            spatial_passes: Vec::new(),
            corner_colors: None,
        };
        let mask = Mesh {
            clips: Vec::new(),
            ..mesh.clone()
        };
        let plan = FramePlan {
            model,
            width: 100,
            height: 100,
            mask_count: 1,
            smoothing: true,
            clear: [0; 4],
            viewport: affine(50.0),
            deformers: Vec::new(),
            atlases: vec![texture],
            meshes: vec![mask, mesh],
            ops: vec![
                Op::ClearMask { mask: 0 },
                Op::DrawMask { mask: 0, mesh: 0 },
                Op::EndMask { mask: 0 },
                Op::DrawColor { mesh: 1 },
            ],
        };
        let draws = plan_emote_draws(&plan);
        let [draw] = &draws[..] else {
            panic!("{draws:?}");
        };
        assert_eq!((draw.texture.0, draw.blend_index), (1, 1));
        assert_eq!(draw.stencil_initial_reference, 0);
        assert_eq!(draw.stencil_final_reference, 1);
        assert_eq!(draw.stencil_groups.len(), 1);
        assert_eq!(draw.stencil_groups[0].sources[0].vertices.len(), 6);
        let (first, last) = (&draw.vertices[0], &draw.vertices[5]);
        assert_eq!(
            (first.clip_position, last.clip_position),
            ([0.0; 2], [1.0, -1.0])
        );
        assert_eq!((first.texcoord, last.texcoord), ([0.5, 0.0], [1.0; 2]));
        assert_eq!(
            (first.color, first.blend_mode),
            ([1.0, 0.5, 0.5, 0.5], 17.0)
        );
    }
}
