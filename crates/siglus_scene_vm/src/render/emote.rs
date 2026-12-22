use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Context, Result};
use mikage_motion::Model;
use mikage_motion_wgpu::{Load, Renderer};

use crate::emote::EmoteRenderPacket;

use super::GpuTexture;

const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

struct Target {
    output: GpuTexture,
    alpha_readback_version: Option<u64>,
    model: Arc<Model>,
    /// `None` until something is drawn.
    version: Option<u64>,
}

/// Draws each Emote object into a texture of its own (premultiplied alpha).
pub(super) struct EmoteCompositor {
    /// Created for the first Emote object. `None` inside when the device
    /// cannot draw them.
    renderer: Option<Option<Renderer>>,
    targets: HashMap<u64, Target>,
}

impl std::fmt::Debug for EmoteCompositor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmoteCompositor")
            .field("targets", &self.targets.keys())
            .finish_non_exhaustive()
    }
}

impl EmoteCompositor {
    pub(super) fn new() -> Self {
        Self {
            renderer: None,
            targets: HashMap::new(),
        }
    }

    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        packet: &EmoteRenderPacket,
    ) -> Result<()> {
        let renderer = self.renderer.get_or_insert_with(|| {
            Renderer::new(device.clone(), queue.clone(), TARGET_FORMAT)
                .inspect_err(|err| log::error!("Emote objects cannot be drawn: {err}"))
                .ok()
        });
        let Some(renderer) = renderer else {
            return Ok(());
        };
        let size = (packet.width, packet.height);
        let current = self
            .targets
            .remove(&packet.render_id)
            .filter(|target| (target.output.width, target.output.height) == size);
        let mut target = current.unwrap_or_else(|| Target {
            output: create_output(device, size),
            alpha_readback_version: None,
            model: packet.plan.model.clone(),
            version: None,
        });
        // Drive map_async callbacks without blocking. This is also valid on
        // wasm32, where Maintain::Wait is not available as a synchronous path.
        device.poll(wgpu::PollType::Poll);
        if target.version != Some(packet.version) {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("siglus-emote-object-encoder"),
            });
            renderer
                .render(
                    &mut encoder,
                    &packet.plan,
                    &target.output._tex,
                    Load::Transparent,
                )
                .context("failed to draw an Emote object")?;
            queue.submit(Some(encoder.finish()));
            target.model = packet.plan.model.clone();
            target.version = Some(packet.version);
        }
        if packet.alpha_readback
            && !packet.has_current_hit_surface()
            && target.alpha_readback_version != Some(packet.version)
        {
            schedule_alpha_readback(device, queue, &target, packet);
            target.alpha_readback_version = Some(packet.version);
        }
        self.targets.insert(packet.render_id, target);
        Ok(())
    }

    pub(super) fn texture(&self, render_id: u64) -> Option<&GpuTexture> {
        self.targets.get(&render_id).map(|target| &target.output)
    }

    pub(super) fn retain_render_ids(&mut self, live: &HashSet<u64>) {
        let count = self.targets.len();
        self.targets.retain(|render_id, _| live.contains(render_id));
        if self.targets.len() != count
            && let Some(Some(renderer)) = &mut self.renderer
        {
            let models: Vec<&Model> = self.targets.values().map(|t| &*t.model).collect();
            renderer.retain(&models);
        }
    }
}

fn schedule_alpha_readback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &Target,
    packet: &EmoteRenderPacket,
) {
    let width = packet.width.max(1);
    let height = packet.height.max(1);
    let unpadded_bytes_per_row = width.saturating_mul(4);
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
    let buffer = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("siglus-emote-alpha-readback"),
        size: padded_bytes_per_row as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    }));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("siglus-emote-alpha-readback-encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target.output._tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: buffer.as_ref(),
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let callback_buffer = buffer.clone();
    let callback_packet = packet.clone();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            if let Err(err) = result {
                log::error!("Emote alpha readback failed: {err}");
                return;
            }
            let width = callback_packet.width as usize;
            let height = callback_packet.height as usize;
            let row_bytes = width.saturating_mul(4);
            let data = match callback_buffer.slice(..).get_mapped_range() {
                Ok(data) => data,
                Err(error) => {
                    log::error!("Emote alpha mapped range failed: {error}");
                    callback_buffer.unmap();
                    return;
                }
            };
            let mut alpha = vec![0u8; width.saturating_mul(height)];
            for y in 0..height {
                let src_offset = y.saturating_mul(padded_bytes_per_row as usize);
                let src_end = src_offset.saturating_add(row_bytes);
                if src_end > data.len() {
                    break;
                }
                for x in 0..width {
                    alpha[y * width + x] = data[src_offset + x * 4 + 3];
                }
            }
            drop(data);
            callback_buffer.unmap();
            callback_packet.publish_hit_alpha(alpha);
        });
}

fn create_output(device: &wgpu::Device, (width, height): (u32, u32)) -> GpuTexture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("siglus-emote-object-output"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TARGET_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("siglus-emote-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    GpuTexture {
        _tex: tex,
        view,
        sampler,
        width,
        height,
        version: 0,
    }
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;

    /// Renders a game's Emote model through the compositor into a PNG.
    ///
    /// ```text
    /// EMOTE_SNAPSHOT_PROJECT=<game> EMOTE_SNAPSHOT_OUT=out.png \
    ///   EMOTE_SNAPSHOT_SOURCES='a.psb|b.psb' EMOTE_SNAPSHOT_TIMELINES=$'0,name\n1,other' \
    ///   cargo test -p siglus_scene_vm --lib emote_snapshot -- --ignored
    /// ```
    /// Optional: EMOTE_SNAPSHOT_SIZE (square side, default 2048),
    /// EMOTE_SNAPSHOT_REP ("x,y", default "0,0"), EMOTE_SNAPSHOT_FRAMES (60).
    #[test]
    #[ignore = "requires EMOTE_SNAPSHOT_PROJECT and a GPU"]
    fn emote_snapshot() {
        let var = |name: &str| std::env::var(name).ok();
        let project = std::path::PathBuf::from(var("EMOTE_SNAPSHOT_PROJECT").unwrap());
        let out = var("EMOTE_SNAPSHOT_OUT").unwrap_or_else(|| "emote_snapshot.png".into());
        let sources = var("EMOTE_SNAPSHOT_SOURCES").unwrap();
        let sources: Vec<Vec<u8>> = sources
            .split('|')
            .map(|name| std::fs::read(project.join("dat").join(name)).unwrap())
            .collect();
        let key = siglus_assets::key_toml::load_emote_key_from_project_dir(&project).unwrap();
        let mut runtime = crate::emote::SiglusEmoteRuntime::from_psb_sources(
            &sources.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            key,
        )
        .unwrap();
        for entry in var("EMOTE_SNAPSHOT_TIMELINES").unwrap_or_default().lines() {
            if let Some((flags, name)) = entry.split_once(',') {
                runtime
                    .play_timeline(name, flags.trim().parse().unwrap())
                    .unwrap();
            }
        }
        let frames: usize = var("EMOTE_SNAPSHOT_FRAMES").map_or(60, |v| v.parse().unwrap());
        for _ in 0..frames {
            runtime.progress_ms(16).unwrap();
        }
        let side: i64 = var("EMOTE_SNAPSHOT_SIZE").map_or(2048, |v| v.parse().unwrap());
        let (rep_x, rep_y) = var("EMOTE_SNAPSHOT_REP")
            .and_then(|v| {
                let (x, y) = v.split_once(',')?;
                Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
            })
            .unwrap_or((0, 0));
        let packet = runtime.packet(side, side, rep_x, rep_y, false).unwrap();

        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let mut compositor = EmoteCompositor::new();
        compositor.prepare(&device, &queue, &packet).unwrap();
        let texture = compositor.texture(packet.render_id).unwrap();

        let (width, height) = (packet.width, packet.height);
        let padded = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: padded as u64 * height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture._tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely());
        let data = buffer.slice(..).get_mapped_range().unwrap();
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for row in data.chunks(padded as usize).take(height as usize) {
            rgba.extend_from_slice(&row[..(width * 4) as usize]);
        }
        image::save_buffer(&out, &rgba, width, height, image::ColorType::Rgba8).unwrap();
        eprintln!("meshes={} -> {out}", packet.plan.colored().count());
    }
}
