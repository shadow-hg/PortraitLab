//! Local model manager. Only immutable, size- and SHA-256-pinned payloads are installed.
//! No installer, shell or package manager is invoked.
use anyhow::{bail, ensure, Context, Result};
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::Duration,
};

pub struct Bundle {
    pub title: &'static str,
    pub note: &'static str,
    pub source: &'static str,
    pub files: &'static [Asset],
}
pub struct Asset {
    pub name: &'static str,
    url: &'static str,
    mirrors: [&'static str; 2],
    bytes: u64,
    sha: &'static str,
}
impl Asset {
    pub fn sources(&self) -> [&'static str; 3] {
        [self.url, self.mirrors[0], self.mirrors[1]]
    }
    pub fn expected_sha(&self) -> &'static str {
        if self.name == RUNTIME.name {
            DLL_SHA
        } else {
            self.sha
        }
    }
    pub fn verify(&self, dir: &Path) -> bool {
        let file = dir.join(self.name);
        if !file.is_file() || file.is_symlink() {
            return false;
        }
        let expected = if self.name == RUNTIME.name {
            14854696
        } else {
            self.bytes
        };
        file.metadata().is_ok_and(|m| m.len() == expected)
            && digest(&file).is_ok_and(|hash| hash == self.expected_sha())
    }
}
pub const RUNTIME:Asset=Asset{
    name:"onnxruntime.dll",
    url:"https://files.pythonhosted.org/packages/a8/01/e536397b03e4462d3260aee5387e6f606c8fa9d2b20b1728f988c3c72891/onnxruntime-1.22.1-cp311-cp311-win_amd64.whl",
        mirrors:["https://pypi.tuna.tsinghua.edu.cn/packages/a8/01/e536397b03e4462d3260aee5387e6f606c8fa9d2b20b1728f988c3c72891/onnxruntime-1.22.1-cp311-cp311-win_amd64.whl","https://mirrors.aliyun.com/pypi/packages/a8/01/e536397b03e4462d3260aee5387e6f606c8fa9d2b20b1728f988c3c72891/onnxruntime-1.22.1-cp311-cp311-win_amd64.whl"],
    bytes:12689881,
    sha:"f28a42bb322b4ca6d255531bb334a2b3e21f172e37c1741bd5e66bc4b7b61f03",
};
const DLL_SHA: &str = "b7d046825412fe3d6c582145f527a197817b2ed717a3a3f21c6e81896f5fce48";
pub const BUNDLES:&[Bundle]=&[
    Bundle{title:"人脸精修 · YuNet + BiSeNet",note:"最多 8 人，皮肤、眼周、嘴唇与五官分区。分区权重仅用于非商业研究。",source:"https://github.com/yakhyo/face-parsing",files:&[
        Asset{name:"face.onnx",url:"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        mirrors:["https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx","https://hf-mirror.com/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"],bytes:232589,sha:"8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"},
        Asset{name:"parts.onnx",url:"https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx",
        mirrors:["https://api.github.com/repos/yakhyo/face-parsing/releases/assets/328506634","https://gh-proxy.com/https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx"],bytes:53205364,sha:"0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f"},
    ]},
    Bundle{title:"服装分割 · SegFormer B0",note:"检测衣物、四肢和头发，限制褶皱处理范围。",source:"https://huggingface.co/Xenova/segformer_b0_clothes",files:&[
        Asset{name:"human.onnx",url:"https://huggingface.co/Xenova/segformer_b0_clothes/resolve/a2489ea8e7ec1ee912190546bad31a4906ccca76/onnx/model.onnx",
        mirrors:["https://modelscope.cn/models/Xenova/segformer_b0_clothes/resolve/master/onnx/model.onnx","https://hf-mirror.com/Xenova/segformer_b0_clothes/resolve/a2489ea8e7ec1ee912190546bad31a4906ccca76/onnx/model.onnx"],bytes:15199746,sha:"02e6f1545475bc549184b6710487555b4b73eb08354cc3a480fb4fab1473a9d3"}
    ]},
    Bundle{title:"主体分割 · U²-Net P",note:"改善主体、背景选区与局部调整。",source:"https://github.com/danielgatis/rembg",files:&[
        Asset{name:"seg.onnx",url:"https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        mirrors:["https://huggingface.co/nfa04/u2netp-onnx/resolve/main/u2netp.onnx","https://api.github.com/repos/danielgatis/rembg/releases/assets/85857953"],bytes:4574861,sha:"309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"}
    ]},
    Bundle{title:"景深估计 · Depth Anything V2 Small",note:"估算远近关系，用于镜头虚化、空气透视、远近蒙版。",source:"https://huggingface.co/onnx-community/depth-anything-v2-small",files:&[
        Asset{name:"depth.onnx",url:"https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_quantized.onnx",
        mirrors:["https://modelscope.cn/models/onnx-community/depth-anything-v2-small/resolve/master/onnx/model_quantized.onnx","https://hf-mirror.com/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_quantized.onnx"],bytes:27258801,sha:"fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d"}
    ]},
    Bundle{title:"画笔消除 · LaMa",note:"填补画笔圈出的杂物和较大区域。",source:"https://huggingface.co/Carve/LaMa-ONNX",files:&[
        Asset{name:"lama.onnx",url:"https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx",
        mirrors:["https://hf-mirror.com/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx","https://huggingface.co/IsGarrido/LaMa-ONNX/resolve/main/lama_fp32.onnx"],bytes:208044816,sha:"1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"}
    ]}
];
impl Bundle {
    #[cfg(test)]
    pub fn present(&self, dir: &Path) -> bool {
        self.files.iter().all(|f| dir.join(f.name).is_file())
    }
    pub fn mb(&self) -> f32 {
        self.files.iter().map(|f| f.bytes).sum::<u64>() as f32 / 1e6
    }
}
pub enum Event {
    Progress(String, f32),
    Done(Result<(), String>),
}
pub struct Download {
    pub rx: mpsc::Receiver<Event>,
    pub stop: Arc<AtomicBool>,
    pub label: String,
    pub progress: f32,
}
impl Drop for Download {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}
impl Download {
    pub fn launch(dir: PathBuf, indices: Vec<usize>) -> Self {
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = stop.clone();
        std::thread::spawn(move || {
            let result = install(&dir, &indices, &cancel, |msg, p| {
                let _ = tx.send(Event::Progress(msg, p));
            });
            let _ = tx.send(Event::Done(result.map_err(|e| format!("{e:#}"))));
        });
        Self {
            rx,
            stop,
            label: "正在连接…".into(),
            progress: 0.,
        }
    }
}
fn digest(path: &Path) -> Result<String> {
    let mut h = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut h)?;
    Ok(hex::encode(h.finalize()))
}
fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "已取消下载");
    Ok(())
}
struct Partial(PathBuf);
impl Drop for Partial {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn stage(dir: &Path) -> Result<(Partial, std::fs::File)> {
    let file = dir.join(format!(".{}.part", uuid::Uuid::new_v4()));
    let writer = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&file)?;
    Ok((Partial(file), writer))
}
fn runtime_payload(dir: &Path, archive: &Path) -> Result<Partial> {
    // The exact wheel is authenticated first. Only read the pinned DLL's deflate
    // stream, never extract paths, Python modules or bootstrappers from the archive.
    use std::io::{Seek, SeekFrom};
    let mut wheel = std::fs::File::open(archive)?;
    wheel.seek(SeekFrom::Start(44204))?;
    let mut decoder = flate2::read::DeflateDecoder::new(wheel.take(5457445)).take(14854697);
    let (part, mut out) = stage(dir)?;
    ensure!(
        std::io::copy(&mut decoder, &mut out)? == 14854696,
        "运行库长度异常"
    );
    out.sync_all()?;
    drop(out);
    ensure!(digest(&part.0)? == DLL_SHA, "运行库校验失败");
    Ok(part)
}
// Carry the last successful mirror across ranges. Limit fallback to the
// pinned list and revalidate the complete file even when ranges are mixed.
fn try_sources<T>(
    sources: &[&str],
    preferred: &std::sync::atomic::AtomicUsize,
    cancel: &AtomicBool,
    mut get: impl FnMut(&str) -> Result<T>,
) -> Result<T> {
    let start = preferred.load(Ordering::Relaxed) % sources.len();
    let mut failures = Vec::new();
    for n in 0..sources.len() {
        check_cancel(cancel)?;
        let i = (start + n) % sources.len();
        match get(sources[i]) {
            Ok(data) => {
                preferred.store(i, Ordering::Relaxed);
                return Ok(data);
            }
            Err(e) => {
                failures.push(format!("源 {} · {}", i + 1, e));
            }
        }
    }
    bail!(
        "所有下载源均不可用，请重试或使用手动下载。{}",
        failures.join(" / ")
    )
}
fn fetch(
    client: &Client,
    dir: &Path,
    asset: &Asset,
    cancel: &AtomicBool,
    report: impl Fn(f32) + Sync,
) -> Result<Partial> {
    let urls = asset.sources();
    let part = fetch_ranges(client, dir, asset, &urls, cancel, &report)?;
    if digest(&part.0)? == asset.sha {
        return Ok(part);
    }
    drop(part);
    // A mirror might return a different payload of exactly the same size.
    for url in urls {
        check_cancel(cancel)?;
        if let Ok(part) = fetch_ranges(client, dir, asset, &[url], cancel, &report) {
            if digest(&part.0)? == asset.sha {
                return Ok(part);
            }
        }
    }
    bail!("下载文件与预设的 SHA-256 不符，未安装")
}
fn fetch_ranges(
    client: &Client,
    dir: &Path,
    asset: &Asset,
    sources: &[&str],
    cancel: &AtomicBool,
    report: &(impl Fn(f32) + Sync),
) -> Result<Partial> {
    let (part, mut file) = stage(dir)?;
    // Bound each transfer. Interrupts or a dropped connection retry only the affected range.
    const CHUNK: u64 = 4 * 1024 * 1024;
    use rayon::prelude::*;
    let preferred = std::sync::atomic::AtomicUsize::new(0);
    let count = asset.bytes.div_ceil(CHUNK);
    let received = std::sync::atomic::AtomicU64::new(0);
    for base in (0..count).step_by(4) {
        let chunks: Result<Vec<_>> = (base..(base + 4).min(count))
            .into_par_iter()
            .map(|i| {
                let offset = i * CHUNK;
                let end = (offset + CHUNK).min(asset.bytes) - 1;
                // A retry must not count the same bytes twice.
                let mut seen = 0usize;
                try_sources(sources, &preferred, cancel, |url| {
                    check_cancel(cancel)?;
                    let mut req = client
                        .get(url)
                        .header(reqwest::header::ACCEPT, "application/octet-stream")
                        .timeout(Duration::from_secs(150));
                    if count > 1 {
                        req = req.header(reqwest::header::RANGE, format!("bytes={offset}-{end}"));
                    }
                    let res = req.send()?.error_for_status()?;
                    if count > 1 {
                        let range = format!("bytes {offset}-{end}/{}", asset.bytes);
                        ensure!(
                            res.status() == reqwest::StatusCode::PARTIAL_CONTENT
                                && res
                                    .headers()
                                    .get(reqwest::header::CONTENT_RANGE)
                                    .and_then(|s| s.to_str().ok())
                                    == Some(&range),
                            "服务器未返回要求的分段"
                        );
                    }
                    let expected = (end + 1 - offset) as usize;
                    let mut bytes = Vec::with_capacity(expected);
                    let mut reader = res.take(expected as u64 + 1);
                    let mut buf = [0u8; 32768];
                    loop {
                        check_cancel(cancel)?;
                        let n = reader.read(&mut buf)?;
                        if n == 0 {
                            break;
                        }
                        bytes.extend_from_slice(&buf[..n]);
                        if bytes.len() > seen
                            && (bytes.len() >= seen + 65536 || bytes.len() == expected)
                        {
                            let delta = (bytes.len() - seen) as u64;
                            let total = received.fetch_add(delta, Ordering::Relaxed) + delta;
                            report((total as f32 / asset.bytes as f32).min(1.));
                            seen = bytes.len();
                        }
                    }
                    ensure!(bytes.len() == expected, "下载长度错误");
                    Ok(bytes)
                })
            })
            .collect();
        for chunk in chunks? {
            check_cancel(cancel)?;
            file.write_all(&chunk)?;
        }
    }
    file.sync_all()?;
    drop(file);
    Ok(part)
}
pub fn install(
    dir: &Path,
    indices: &[usize],
    cancel: &AtomicBool,
    notify: impl Fn(String, f32) + Sync,
) -> Result<()> {
    check_cancel(cancel)?;
    std::fs::create_dir_all(dir)?;
    let client = Client::builder()
        .https_only(true)
        .user_agent("PortraitLab/0.22")
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(3600))
        .redirect(reqwest::redirect::Policy::limited(8))
        .build()?;
    let mut files = vec![&RUNTIME];
    for &idx in indices {
        let b = BUNDLES.get(idx).context("未知模型包")?;
        files.extend(b.files);
    }
    // Retain completed, verified downloads if a later file fails or the
    // user cancels. Recheck cache entries on every use before activation.
    let cache = dir.join(".downloads");
    std::fs::create_dir_all(&cache)?;
    ensure!(!cache.is_symlink(), "下载缓存不应是符号链接");
    let mut pending = Vec::new();
    let total = files.iter().map(|a| a.bytes).sum::<u64>() as f32;
    for (i, asset) in files.iter().enumerate() {
        let complete = files[..i].iter().map(|a| a.bytes).sum::<u64>() as f32;
        check_cancel(cancel)?;
        let path = dir.join(asset.name);
        let report = |p: f32| {
            notify(
                format!(
                    "{} · {:.1} / {:.1} MB",
                    if i == 0 {
                        "推理运行库"
                    } else {
                        asset.name
                    },
                    p * asset.bytes as f32 / 1e6,
                    asset.bytes as f32 / 1e6
                ),
                (complete + p * asset.bytes as f32) / total,
            )
        };
        if path.exists() {
            if asset.verify(dir) || (i == 0 && trusted_custom(dir)) {
                report(1.);
                continue;
            }
            bail!("{} 已存在且版本不同，已保留原文件", asset.name);
        }
        report(0.);
        let expected = if i == 0 { DLL_SHA } else { asset.sha };
        let cached = cache.join(expected);
        if cached.is_file() && !cached.is_symlink() && digest(&cached)? == expected {
            report(1.);
        } else {
            let part = fetch(&client, dir, asset, cancel, report)
                .with_context(|| format!("下载 {} 失败", asset.name))?;
            let part = if i == 0 {
                runtime_payload(dir, &part.0)?
            } else {
                part
            };
            std::fs::rename(&part.0, &cached)?;
        }
        pending.push((cached, path));
    }
    check_cancel(cancel)?;
    for (cached, path) in pending {
        ensure!(!path.exists(), "{} 已存在，停止以防覆盖", path.display());
        std::fs::rename(cached, path)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failover_is_sticky_and_respects_cancel() {
        let urls = ["official", "mirror1", "mirror2"];
        let selected = std::sync::atomic::AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let mut visits = Vec::new();
        let result = try_sources(&urls, &selected, &stop, |url| {
            visits.push(url.to_string());
            ensure!(url == "mirror2", "missing");
            Ok(42)
        })
        .unwrap();
        assert_eq!(result, 42);
        assert_eq!(visits, urls);
        assert_eq!(
            try_sources(&urls, &selected, &stop, |url| Ok(url.to_owned())).unwrap(),
            "mirror2"
        );
        stop.store(true, Ordering::Relaxed);
        assert!(try_sources::<()>(&urls, &selected, &stop, |_| unreachable!()).is_err());
        for asset in std::iter::once(&RUNTIME).chain(BUNDLES.iter().flat_map(|b| b.files)) {
            let sources = asset.sources();
            assert_eq!(
                sources
                    .iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len(),
                3
            );
            assert!(sources.iter().all(|u| u.starts_with("https://")));
        }
    }
    #[test]
    fn cancel_before_download() {
        assert!(install(Path::new("."), &[0], &AtomicBool::new(true), |_, _| {}).is_err());
    }
    #[test]
    #[ignore = "downloads pinned public model files into an isolated folder"]
    fn download_models() -> Result<()> {
        let dir = PathBuf::from(std::env::var_os("PORTRAITLAB_DOWNLOAD_TEST").unwrap());
        let ids: Vec<usize> = std::env::var("PORTRAITLAB_BUNDLES")
            .unwrap_or_else(|_| "0,1".into())
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect();
        let d = Download::launch(dir.clone(), ids.clone());
        let mut last = 0;
        loop {
            match d.rx.recv()? {
                Event::Progress(name, p) => {
                    if (p * 20.) as usize != last {
                        last = (p * 20.) as usize;
                        println!("{name}");
                    }
                }
                Event::Done(r) => {
                    r.map_err(anyhow::Error::msg)?;
                    break;
                }
            }
        }
        for idx in ids {
            ensure!(BUNDLES[idx].present(&dir));
        }
        ensure!(digest(&dir.join("onnxruntime.dll"))? == DLL_SHA);
        Ok(())
    }
}

#[cfg(test)]
mod scan_tests {
    #[test]
    fn malformed_files_and_incomplete_face_bundle_are_not_ready() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let dir = root.join("models");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("face.onnx"), b"<html>404</html>").unwrap();
        std::fs::write(dir.join("onnxruntime.dll"), b"PK").unwrap();
        let status = crate::vision::OnnxPackStatus::scan(&root);
        assert!(!status.portrait && !status.runtime_dll_found && status.warnings.len() == 2);
        assert!(dir.join("face.onnx").is_file());
        std::fs::remove_file(dir.join("face.onnx")).unwrap();
        std::fs::remove_file(dir.join("onnxruntime.dll")).unwrap();
        std::fs::remove_dir(dir).unwrap();
        std::fs::remove_dir(root).unwrap();
    }
}

pub fn custom_digests(dir: &Path) -> Result<String> {
    let rt = dir.join(RUNTIME.name);
    let dml = dir.join("DirectML.dll");
    ensure!(
        rt.is_file() && !rt.is_symlink() && dml.is_file() && !dml.is_symlink(),
        "自备运行库需要两个有效文件"
    );
    Ok(format!("{}\n{}", digest(&rt)?, digest(&dml)?))
}
pub fn trusted_custom(dir: &Path) -> bool {
    let Ok(saved) = std::fs::read_to_string(dir.join(".portraitlab-trusted")) else {
        return false;
    };
    custom_digests(dir).is_ok_and(|s| s == saved)
}

#[test]
fn trust_covers_both_custom_runtime_files_and_expires_on_change() -> Result<()> {
    let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(RUNTIME.name), b"fixture")?;
    assert!(custom_digests(&dir).is_err());
    std::fs::write(dir.join("DirectML.dll"), b"fixture")?;
    assert!(!trusted_custom(&dir));
    std::fs::write(dir.join(".portraitlab-trusted"), custom_digests(&dir)?)?;
    assert!(trusted_custom(&dir));
    for name in ["DirectML.dll", RUNTIME.name] {
        std::fs::write(dir.join(name), b"changed")?;
        assert!(!trusted_custom(&dir));
        std::fs::write(dir.join(name), b"fixture")?;
    }
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
