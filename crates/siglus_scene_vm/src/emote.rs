//! Siglus OBJECT Emote host adapter.
//!
//! MikageMotion owns PSB parsing, timeline/physics state and the draw list.
//! This module only adapts the original Siglus object contract around it.

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use std::cell::Cell;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use anyhow::{Context, Result, bail};
use mikage_motion::{FramePlan, Model, ParseOptions, PlayFlags, Player, Texture};

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
static NEXT_RENDER_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
thread_local! {
    static NEXT_RENDER_ID: Cell<u64> = Cell::new(1);
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn next_render_id() -> u64 {
    NEXT_RENDER_ID.fetch_add(1, Ordering::Relaxed)
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn next_render_id() -> u64 {
    NEXT_RENDER_ID.with(|next| {
        let id = next.get();
        next.set(id.wrapping_add(1).max(1));
        id
    })
}

#[derive(Debug, Clone)]
struct EmoteHitSurface {
    version: u64,
    width: u32,
    height: u32,
    alpha: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct EmoteRenderPacket {
    pub render_id: u64,
    /// Changes whenever the picture does.
    pub version: u64,
    pub width: u32,
    pub height: u32,
    pub alpha_readback: bool,
    /// The draw list, placed on the `width` by `height` render target.
    pub plan: Arc<FramePlan>,
    hit_surface: Arc<RwLock<Option<EmoteHitSurface>>>,
}

/// The atlases of every file `model` was loaded from. Draws of the console
/// renderers name them by their position.
#[cfg_attr(not(any(target_os = "horizon", target_os = "vita")), allow(dead_code))]
pub(crate) fn atlases(model: &Model) -> impl Iterator<Item = &Arc<Texture>> {
    let archives = model.archives.iter().map(|archive| &**archive);
    std::iter::once(model)
        .chain(archives)
        .flat_map(|archive| archive.sources.values())
        .map(|atlas| &atlas.texture)
}

impl EmoteRenderPacket {
    pub fn alpha_hit_test(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 {
            return false;
        }
        let Ok(surface) = self.hit_surface.read() else {
            return false;
        };
        let Some(surface) = surface.as_ref() else {
            return false;
        };
        if surface.version != self.version
            || surface.width != self.width
            || surface.height != self.height
        {
            return false;
        }
        let x = x as u32;
        let y = y as u32;
        if x >= surface.width || y >= surface.height {
            return false;
        }
        surface
            .alpha
            .get((y as usize) * (surface.width as usize) + x as usize)
            .copied()
            .unwrap_or(0)
            != 0
    }

    pub(crate) fn has_current_hit_surface(&self) -> bool {
        let Ok(surface) = self.hit_surface.read() else {
            return false;
        };
        surface.as_ref().is_some_and(|surface| {
            surface.version == self.version
                && surface.width == self.width
                && surface.height == self.height
        })
    }

    pub(crate) fn publish_hit_alpha(&self, alpha: Vec<u8>) {
        if alpha.len() != self.width as usize * self.height as usize {
            return;
        }
        let Ok(mut surface) = self.hit_surface.write() else {
            return;
        };
        if surface
            .as_ref()
            .is_some_and(|current| current.version > self.version)
        {
            return;
        }
        *surface = Some(EmoteHitSurface {
            version: self.version,
            width: self.width,
            height: self.height,
            alpha,
        });
    }
}

/// Placement of the model on its render target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Placement {
    width: u32,
    height: u32,
    rep_x: i64,
    rep_y: i64,
}

#[derive(Clone)]
struct Shown {
    placement: Placement,
    /// The player's plan, the same object as long as the pose stays the same.
    source: Arc<FramePlan>,
    placed: Arc<FramePlan>,
}

pub struct SiglusEmoteRuntime {
    player: Player,
    shown: Option<Shown>,
    render_id: u64,
    version: u64,
    hit_surface: Arc<RwLock<Option<EmoteHitSurface>>>,
}

impl std::fmt::Debug for SiglusEmoteRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SiglusEmoteRuntime")
            .field("render_id", &self.render_id)
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

impl Clone for SiglusEmoteRuntime {
    fn clone(&self) -> Self {
        Self {
            // Copying only evaluates the current pose once more, which has
            // succeeded before.
            player: self
                .player
                .try_clone()
                .expect("a valid Emote player can be copied"),
            shown: self.shown.clone(),
            render_id: self.render_id,
            version: self.version,
            hit_surface: self.hit_surface.clone(),
        }
    }
}

impl SiglusEmoteRuntime {
    pub fn from_psb_bytes(data: &[u8], key: Option<u32>) -> Result<Self> {
        Self::from_psb_sources(&[data], key)
    }

    /// One player over the models of all CREATE_EMOTE files, commonly a body,
    /// a head and the shared timelines.
    pub fn from_psb_sources(sources: &[&[u8]], key: Option<u32>) -> Result<Self> {
        if sources.is_empty() {
            bail!("CREATE_EMOTE requires at least one PSB source");
        }
        let mut options = ParseOptions {
            key,
            accept_mdf: true,
            ..ParseOptions::default()
        };
        let model =
            Model::compose(sources, &mut options).context("failed to load the Emote model")?;
        Self::from_model(model)
    }

    fn from_model(model: Model) -> Result<Self> {
        // CreatePlayer does not autoplay; the script starts shared timelines.
        let player = Player::new(Arc::new(model)).context("failed to create the Emote player")?;
        Ok(Self {
            player,
            shown: None,
            render_id: next_render_id(),
            version: 1,
            hit_surface: Arc::new(RwLock::new(None)),
        })
    }

    pub fn clone_for_object(&self) -> Self {
        let mut cloned = self.clone();
        // C_elm_object::copy clones the player but creates a fresh render target.
        cloned.render_id = next_render_id();
        cloned.hit_surface = Arc::new(RwLock::new(None));
        cloned
    }

    pub fn progress_ms(&mut self, ms: i32) -> Result<()> {
        if ms <= 0 {
            return Ok(());
        }
        // Original `EmoteUpdate`: player->Progress(ms * 60 / 1000).
        // Siglus does not clamp this delta.
        self.player
            .progress(ms as f32 * 60.0 / 1000.0)
            .context("Emote Progress failed")
    }

    /// Takes effect with the next `progress_ms`, like the original's
    /// SetVariable.
    pub fn set_face_talk(&mut self, value: f32) -> Result<()> {
        self.player
            .set_variable("face_talk", value, 0.0, 0.0)
            .context("Emote SetVariable(face_talk) failed")
    }

    pub fn play_timeline(&mut self, name: &str, option: i64) -> Result<()> {
        let flags = PlayFlags {
            parallel: option & 1 != 0,
            differential: option & 2 != 0,
            skip_instant: option & 4 != 0,
        };
        self.player
            .play_timeline(name, flags)
            .and_then(|()| self.player.progress(0.0))
            .with_context(|| format!("Emote PlayTimeline({name:?}, {option}) failed"))
    }

    /// The no-argument IEmotePlayer::StopTimeline overload used by Siglus.
    pub fn stop_all_timelines(&mut self) -> Result<()> {
        self.player.stop_all_timelines();
        self.player
            .progress(0.0)
            .context("Emote StopTimeline() failed")
    }

    pub fn stop_timeline(&mut self, name: &str) -> Result<()> {
        self.player.stop_timeline(name);
        self.player
            .progress(0.0)
            .with_context(|| format!("Emote StopTimeline({name:?}) failed"))
    }

    pub fn is_animating(&self) -> bool {
        self.player.is_animating()
    }

    pub fn pass(&mut self) -> Result<()> {
        self.player
            .pass()
            .and_then(|()| self.player.progress(0.0))
            .context("Emote Pass failed")
    }

    pub fn skip(&mut self) -> Result<()> {
        self.player
            .skip()
            .and_then(|()| self.player.progress(0.0))
            .context("Emote Skip failed")
    }

    /// The current picture. `None` when it cannot be evaluated.
    pub fn packet(
        &mut self,
        width: i64,
        height: i64,
        rep_x: i64,
        rep_y: i64,
        alpha_readback: bool,
    ) -> Option<Arc<EmoteRenderPacket>> {
        let side = |v: i64| v.clamp(1, MAX_TARGET_SIDE) as u32;
        let placement = Placement {
            width: side(width),
            height: side(height),
            rep_x,
            rep_y,
        };
        let source = match self.player.frame_plan(placement.width, placement.height) {
            Ok(plan) => plan,
            Err(err) => {
                log::error!("Emote draw list failed: {err}");
                return None;
            }
        };
        let plan = match &self.shown {
            Some(shown) if shown.placement == placement && Arc::ptr_eq(&shown.source, &source) => {
                shown.placed.clone()
            }
            _ => {
                let placed = place(&source, rep_x, rep_y);
                self.version = self.version.wrapping_add(1).max(1);
                self.shown = Some(Shown {
                    placement,
                    source,
                    placed: placed.clone(),
                });
                placed
            }
        };
        Some(Arc::new(EmoteRenderPacket {
            render_id: self.render_id,
            version: self.version,
            width: placement.width,
            height: placement.height,
            alpha_readback,
            plan,
            hit_surface: self.hit_surface.clone(),
        }))
    }
}

/// Side limit of a render target.
const MAX_TARGET_SIDE: i64 = 8192;

/// The model origin is at the target's centre. The original's world transform
/// then moves the model by (-rep_x, +rep_y).
fn place(plan: &Arc<FramePlan>, rep_x: i64, rep_y: i64) -> Arc<FramePlan> {
    if (rep_x, rep_y) == (0, 0) {
        return plan.clone();
    }
    let mut placed = FramePlan::clone(plan);
    placed.viewport.tx -= rep_x as f64;
    placed.viewport.ty += rep_y as f64;
    Arc::new(placed)
}

#[cfg(test)]
mod physics_regression_tests {
    use super::*;

    fn variables(runtime: &SiglusEmoteRuntime) -> std::collections::BTreeMap<String, f32> {
        let player = &runtime.player;
        (0..player.variable_count())
            .filter_map(|index| player.variable_label(index))
            .map(|name| (name.to_owned(), player.variable(name)))
            .collect()
    }

    #[test]
    #[ignore = "requires SIGLUS_EMOTE_TEST_PROJECT pointing to 神待少女纱波"]
    fn after_idle_physics_is_continuous_and_mouth_updates_preserve_it() {
        let project =
            std::path::PathBuf::from(std::env::var_os("SIGLUS_EMOTE_TEST_PROJECT").unwrap());
        let key = siglus_assets::key_toml::load_emote_key_from_project_dir(&project).unwrap();
        // yu02's body and head both name their source `tex`.
        for (prefix, body, head) in [
            ("bup", "sn01_03制服＋エプロン", "sn01_頭部"),
            ("ap_bup", "sn01_03制服＋エプロン", "sn01_頭部"),
            ("bup", "yu02_02私服", "yu02_頭部"),
            ("ap_bup", "yu02_02私服", "yu02_頭部"),
        ] {
            let sources = [
                format!("{prefix}_{body}.psb"),
                format!("{prefix}_{head}.psb"),
                "bup_共通tl.psb".to_owned(),
            ]
            .map(|name| std::fs::read(project.join("dat").join(name)).unwrap());
            let mut runtime = SiglusEmoteRuntime::from_psb_sources(
                &sources.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                key,
            )
            .unwrap();
            runtime.play_timeline("喜ぶ02", 0).unwrap();
            runtime.skip().unwrap();
            runtime.play_timeline("ポーズA", 1).unwrap();
            runtime.play_timeline("待機ループ00", 2).unwrap();
            let mut previous = std::collections::BTreeMap::<String, f32>::new();
            // Cover several breathing cycles, including initial placement.
            for frame in 0..600 {
                runtime.progress_ms(16).unwrap();
                let before_mouth = variables(&runtime);
                runtime.set_face_talk((frame % 10) as f32 / 10.0).unwrap();
                let values = variables(&runtime);
                assert!(
                    values
                        .keys()
                        .any(|name| name.starts_with("hair_") || name.starts_with("bust_")),
                    "{prefix}_{body}: no physics outputs to check"
                );
                for (name, value) in values
                    .iter()
                    .filter(|(name, _)| name.starts_with("hair_") || name.starts_with("bust_"))
                {
                    assert_eq!(
                        *value, before_mouth[name],
                        "{prefix} {frame} {name}: mouth changed physics"
                    );
                    assert!(value.is_finite());
                    if frame == 0 {
                        assert!(
                            value.abs() < 1.0,
                            "{prefix} {name}: startup impulse {value}"
                        );
                    }
                    if let Some(prev) = previous.insert(name.clone(), *value) {
                        assert!(
                            (value - prev).abs() < 2.0,
                            "{prefix} {frame} {name}: jumped from {prev} to {value}"
                        );
                    }
                }
            }
        }
    }
}
