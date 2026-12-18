#[cfg(windows)]
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use anyhow::{bail, Result};
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use url::{Host, Url};

pub fn is_disallowed_remote_ipv4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_private()
        || ip.is_link_local() // 169.254.0.0/16 (cloud metadata)
        || ip.is_broadcast()
        || ip.is_multicast()
        || ip.is_unspecified() // 0.0.0.0
        || (o[0] == 100 && (o[1] & 0b1100_0000) == 64) // CGNAT 100.64.0.0/10
        || (o[0] == 192 && o[1] == 0 && (o[2] == 0 || o[2] == 2))
        || (o[0] == 198 && (o[1] == 18 || o[1] == 19)) // Benchmarking
        || (o[0] == 198 && o[1] == 51 && o[2] == 100)
        || (o[0] == 203 && o[1] == 0 && o[2] == 113)
        || o[0] >= 240
}

pub fn is_disallowed_remote_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return v4.is_loopback() || is_disallowed_remote_ipv4(v4);
    }
    let s = ip.segments();
    ip.is_unspecified()
        || ip.is_multicast()
        || (s[0] & 0xfe00) == 0xfc00 // Unique local fc00::/7
        || (s[0] & 0xffc0) == 0xfe80 // Link-local fe80::/10
        || (s[0] == 0x2001 && s[1] == 0x0db8) // Documentation
        || s[0] == 0x2002 // 6to4 (can embed private IPv4)
        || (s[0] == 0x2001 && s[1] == 0x0000) // Teredo
}

/// True when `ip` is non-public (loopback, private, link-local, metadata, ULA, CGNAT, etc.).
pub fn is_disallowed_remote_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback() || is_disallowed_remote_ipv4(v4),
        IpAddr::V6(v6) => v6.is_loopback() || is_disallowed_remote_ipv6(v6),
    }
}

/// DNS-level SSRF-hardened resolver for `reqwest`:
/// - Allows explicit `localhost` to resolve ONLY to loopback addresses.
/// - Blocks any remote domain whose DNS records resolve to private, loopback, link-local, or cloud metadata IPs
///   (defeats `*.nip.io`, `*.sslip.io`, internal intranet DNS, and DNS rebinding).
#[derive(Debug, Default)]
pub struct SafeDnsResolver;

impl Resolve for SafeDnsResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().trim().trim_end_matches('.').to_ascii_lowercase();
        Box::pin(async move {
            let is_explicit_localhost = host == "localhost";
            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0))
                .await
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?
                .collect();
            if addrs.is_empty() {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("DNS 无法解析主机: {host}"),
                )) as Box<dyn std::error::Error + Send + Sync>);
            }
            let mut safe = Vec::with_capacity(addrs.len());
            for sa in addrs {
                let ip = sa.ip();
                if is_explicit_localhost {
                    if ip.is_loopback() {
                        safe.push(sa);
                    }
                } else if is_disallowed_remote_ip(ip) {
                    return Err(Box::new(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        format!("SSRF 防护拦截：域名 {host} 解析到受限内网/元数据 IP ({ip})"),
                    )) as Box<dyn std::error::Error + Send + Sync>);
                } else {
                    safe.push(sa);
                }
            }
            if safe.is_empty() {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("SSRF 防护拦截：主机 {host} 无合法目标 IP"),
                )) as Box<dyn std::error::Error + Send + Sync>);
            }
            let iter: Addrs = Box::new(safe.into_iter());
            Ok(iter)
        })
    }
}

pub fn is_loopback_url(raw: &str) -> bool {
    let Ok(u) = Url::parse(raw.trim()) else {
        return false;
    };
    match u.host() {
        Some(Host::Domain(d)) => d.trim_end_matches('.').eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

/// Validate an LLM provider Base URL:
/// - Remote hosts require HTTPS and must NOT target private/metadata/link-local IPs.
/// - Local loopback (`localhost`, `127.0.0.1`, `[::1]`) may use HTTP or HTTPS (for Ollama / LM Studio).
pub fn validate_provider_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let u = Url::parse(trimmed).map_err(|_| anyhow::anyhow!("请输入合法的服务商 URL"))?;
    if !u.username().is_empty() || u.password().is_some() {
        bail!("URL 中不允许嵌入用户名或密码");
    }
    if u.query().is_some() || u.fragment().is_some() {
        bail!("服务商 Base URL 不应包含查询参数或锚点");
    }

    let is_local = match u.host() {
        Some(Host::Domain(d)) => {
            let dl = d.trim_end_matches('.').to_ascii_lowercase();
            if dl.is_empty() {
                bail!("服务商主机名不能为空");
            }
            if dl.ends_with(".internal")
                || dl.ends_with(".local")
                || dl == "metadata.google.internal"
                || dl == "metadata"
            {
                bail!("禁止访问内网或云元数据主机: {d}");
            }
            if dl.ends_with(".localhost") {
                bail!("仅允许明确使用 localhost，不允许子域名绕过: {d}");
            }
            dl == "localhost"
        }
        Some(Host::Ipv4(ip)) => {
            if ip.is_loopback() {
                true
            } else if is_disallowed_remote_ipv4(ip) {
                bail!("禁止访问内网、链路本地或云元数据 IP: {ip}");
            } else {
                false
            }
        }
        Some(Host::Ipv6(ip)) => {
            if ip.is_loopback() {
                true
            } else if is_disallowed_remote_ipv6(ip) {
                bail!("禁止访问内网、链路本地或特殊用途 IPv6: {ip}");
            } else {
                false
            }
        }
        None => bail!("服务商 URL 缺少主机地址"),
    };

    if u.scheme() != "https" && !(u.scheme() == "http" && is_local) {
        bail!("远程服务商必须使用 HTTPS，本机服务可使用 http://127.0.0.1、http://localhost 或 http://[::1]");
    }

    let out = format!(
        "{}://{}{}{}",
        u.scheme(),
        u.host_str().unwrap_or(""),
        u.port().map(|p| format!(":{p}")).unwrap_or_default(),
        u.path().trim_end_matches('/')
    );
    Ok(out)
}

/// Redact raw, URL-encoded, and JSON-escaped forms of a secret from error/diagnostic strings.
pub fn scrub_secret(text: &str, secret: &str) -> String {
    let s = secret.trim();
    if s.len() < 4 {
        return text.to_string();
    }
    let mut out = text.replace(s, "***");
    let url_enc = percent_encoding::utf8_percent_encode(s, percent_encoding::NON_ALPHANUMERIC).to_string();
    if url_enc != s {
        out = out.replace(&url_enc, "***");
    }
    if let Ok(json_quoted) = serde_json::to_string(s) {
        let inner = json_quoted.trim_matches('"');
        if inner != s && inner.len() >= 4 {
            out = out.replace(inner, "***");
        }
    }
    out
}

/// Bind encrypted secret to normalized provider URL so modifying `url` in SQLite cannot redirect a saved key.
#[cfg(windows)]
fn url_entropy(provider_url: &str) -> Vec<u8> {
    let norm = provider_url.trim().trim_end_matches('/').to_ascii_lowercase();
    format!("PortraitLab::DPAPI::v2::{norm}").into_bytes()
}

/// Encrypt a secret string using Windows DPAPI (`CryptProtectData`), scoped to current Windows user
/// AND bound to `provider_url` via `pOptionalEntropy`.
#[cfg(windows)]
pub fn dpapi_encrypt_for_url(plaintext: &str, provider_url: &str) -> Result<String> {
    use std::ptr;
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    if plaintext.is_empty() {
        return Ok(String::new());
    }
    let bytes = plaintext.as_bytes();
    let cb_data = u32::try_from(bytes.len()).map_err(|_| anyhow::anyhow!("密钥长度超限"))?;
    let entropy = url_entropy(provider_url);
    let cb_ent = u32::try_from(entropy.len()).map_err(|_| anyhow::anyhow!("URL 长度超限"))?;

    let input = CRYPT_INTEGER_BLOB {
        cbData: cb_data,
        pbData: bytes.as_ptr() as *mut u8,
    };
    let ent_blob = CRYPT_INTEGER_BLOB {
        cbData: cb_ent,
        pbData: entropy.as_ptr() as *mut u8,
    };
    let mut output = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: ptr::null_mut(),
    };
    let ok = unsafe {
        CryptProtectData(
            &input,
            ptr::null(),
            &ent_blob,
            ptr::null_mut(),
            ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut output,
        )
    };
    if ok == 0 || output.pbData.is_null() {
        bail!("Windows DPAPI 加密失败");
    }
    let cipher =
        unsafe { std::slice::from_raw_parts(output.pbData, output.cbData as usize) }.to_vec();
    unsafe {
        LocalFree(output.pbData as _);
    }
    Ok(format!("v2:{}", B64.encode(cipher)))
}

#[cfg(windows)]
fn dpapi_decrypt_raw(cipher: &[u8], entropy: Option<&[u8]>) -> Result<String> {
    use std::ptr;
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    let cb_data = u32::try_from(cipher.len()).map_err(|_| anyhow::anyhow!("密文长度超限"))?;
    let input = CRYPT_INTEGER_BLOB {
        cbData: cb_data,
        pbData: cipher.as_ptr() as *mut u8,
    };
    let ent_blob = entropy.map(|e| CRYPT_INTEGER_BLOB {
        cbData: e.len() as u32,
        pbData: e.as_ptr() as *mut u8,
    });
    let ent_ptr = ent_blob
        .as_ref()
        .map(|b| b as *const CRYPT_INTEGER_BLOB)
        .unwrap_or(ptr::null());

    let mut output = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: ptr::null_mut(),
    };
    let ok = unsafe {
        CryptUnprotectData(
            &input,
            ptr::null_mut(),
            ent_ptr,
            ptr::null_mut(),
            ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut output,
        )
    };
    if ok == 0 || output.pbData.is_null() {
        bail!("Windows DPAPI 解密失败（密钥与当前账号或接口地址不匹配）");
    }
    let len = output.cbData as usize;
    let plain = unsafe { std::slice::from_raw_parts(output.pbData, len) }.to_vec();
    // Zeroize decrypted OS buffer before freeing per Microsoft CryptUnprotectData guidance.
    unsafe {
        ptr::write_bytes(output.pbData, 0, len);
        LocalFree(output.pbData as _);
    }
    String::from_utf8(plain).map_err(|_| anyhow::anyhow!("解密结果非有效 UTF-8"))
}

/// Decrypt a Windows DPAPI base64 blob bound to `provider_url`.
/// Blobs with the `v2:` prefix strictly require matching URL entropy (no un-bound fallback).
#[cfg(windows)]
pub fn dpapi_decrypt_for_url(blob_b64: &str, provider_url: &str) -> Result<String> {
    if blob_b64.is_empty() {
        return Ok(String::new());
    }
    let ent = url_entropy(provider_url);
    if let Some(strict_b64) = blob_b64.strip_prefix("v2:") {
        let cipher = B64
            .decode(strict_b64)
            .map_err(|_| anyhow::anyhow!("本机加密密钥格式损坏"))?;
        return dpapi_decrypt_raw(&cipher, Some(&ent));
    }
    // Legacy pre-v2 blobs: try URL-bound first, reject if clearly tampered when URL-bound fails.
    let cipher = B64
        .decode(blob_b64)
        .map_err(|_| anyhow::anyhow!("本机加密密钥格式损坏"))?;
    dpapi_decrypt_raw(&cipher, Some(&ent))
}

#[cfg(not(windows))]
pub fn dpapi_encrypt_for_url(_plaintext: &str, _provider_url: &str) -> Result<String> {
    bail!("Windows DPAPI 仅在 Windows 平台可用");
}

#[cfg(not(windows))]
pub fn dpapi_decrypt_for_url(_blob_b64: &str, _provider_url: &str) -> Result<String> {
    bail!("Windows DPAPI 仅在 Windows 平台可用");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_validation_enforces_https_loopback_and_ssrf_blocks() {
        assert_eq!(
            validate_provider_url("https://api.openai.com/v1/").unwrap(),
            "https://api.openai.com/v1"
        );
        assert_eq!(
            validate_provider_url("http://127.0.0.1:11434/v1").unwrap(),
            "http://127.0.0.1:11434/v1"
        );
        assert_eq!(
            validate_provider_url("http://[::1]:11434/v1").unwrap(),
            "http://[::1]:11434/v1"
        );
        assert!(validate_provider_url("http://api.openai.com/v1").is_err());
        assert!(validate_provider_url("https://u:p@api.openai.com").is_err());
        // SSRF private/metadata IP checks
        assert!(validate_provider_url("https://169.254.169.254/latest").is_err());
        assert!(validate_provider_url("https://10.0.0.5/v1").is_err());
        assert!(validate_provider_url("https://192.168.1.1/v1").is_err());
        assert!(validate_provider_url("https://[fe80::1]/v1").is_err());
        assert!(validate_provider_url("https://[2002:7f00:0001::1]/v1").is_err());
        assert!(validate_provider_url("http://localhost.attacker.com/v1").is_err());
    }

    #[test]
    fn scrub_secret_hides_raw_and_encoded_forms() {
        let key = "sk-abc+def/123=xyz";
        let raw_err = format!("failed at https://host/?key={key} or %2F");
        let scrubbed = scrub_secret(&raw_err, key);
        assert!(!scrubbed.contains(key));
        assert!(scrubbed.contains("***"));
    }

    #[cfg(windows)]
    #[test]
    fn dpapi_roundtrip_binds_url_and_hides_plaintext() {
        let secret = "sk-test-dpapi-native-998877";
        let url_a = "https://api.openai.com/v1";
        let url_b = "https://evil.example.com/v1";
        let enc = dpapi_encrypt_for_url(secret, url_a).unwrap();
        assert!(enc.starts_with("v2:"), "DPAPI blobs must use strict v2 URL-bound prefix");
        assert!(!enc.contains(secret));
        assert_eq!(dpapi_decrypt_for_url(&enc, url_a).unwrap(), secret);
        // Must fail when decrypted against a different provider URL!
        assert!(dpapi_decrypt_for_url(&enc, url_b).is_err());
    }

    #[test]
    fn ssrf_ip_blocklist_and_domain_guards_block_internal_targets() {
        use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
        // Public IP allowed
        assert!(!is_disallowed_remote_ip(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))));
        // Private / CGNAT / Link-local / Loopback / IPv4-mapped / ULA blocked
        assert!(is_disallowed_remote_ip(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1))));
        assert!(is_disallowed_remote_ip(IpAddr::V4(Ipv4Addr::new(100, 64, 1, 2))));
        assert!(is_disallowed_remote_ip(IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254))));
        assert!(is_disallowed_remote_ip(IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 1))));
        assert!(is_disallowed_remote_ip(IpAddr::V6("::ffff:127.0.0.1".parse().unwrap())));
        // Domain-level guards
        assert!(validate_provider_url("https://api.openai.com./v1").is_ok());
        assert!(validate_provider_url("https://service.local/v1").is_err());
        assert!(validate_provider_url("https://metadata.google.internal/v1").is_err());
    }
}
