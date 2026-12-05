use std::fmt::Write as _;
use std::io::Write as _;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use flate2::Compression;
use flate2::write::ZlibEncoder;
use vgrep_core::DecodedImage;

use crate::backend::ImageCodec;

const PLACEHOLDER: char = '\u{10EEEE}';
const CHUNK_SIZE: usize = 4096;
const MAX_IMAGE_ID: u32 = 0x00FF_FFFF;

const DIACRITICS: [char; 297] = [
    '\u{0305}',
    '\u{030D}',
    '\u{030E}',
    '\u{0310}',
    '\u{0312}',
    '\u{033D}',
    '\u{033E}',
    '\u{033F}',
    '\u{0346}',
    '\u{034A}',
    '\u{034B}',
    '\u{034C}',
    '\u{0350}',
    '\u{0351}',
    '\u{0352}',
    '\u{0357}',
    '\u{035B}',
    '\u{0363}',
    '\u{0364}',
    '\u{0365}',
    '\u{0366}',
    '\u{0367}',
    '\u{0368}',
    '\u{0369}',
    '\u{036A}',
    '\u{036B}',
    '\u{036C}',
    '\u{036D}',
    '\u{036E}',
    '\u{036F}',
    '\u{0483}',
    '\u{0484}',
    '\u{0485}',
    '\u{0486}',
    '\u{0487}',
    '\u{0592}',
    '\u{0593}',
    '\u{0594}',
    '\u{0595}',
    '\u{0597}',
    '\u{0598}',
    '\u{0599}',
    '\u{059C}',
    '\u{059D}',
    '\u{059E}',
    '\u{059F}',
    '\u{05A0}',
    '\u{05A1}',
    '\u{05A8}',
    '\u{05A9}',
    '\u{05AB}',
    '\u{05AC}',
    '\u{05AF}',
    '\u{05C4}',
    '\u{0610}',
    '\u{0611}',
    '\u{0612}',
    '\u{0613}',
    '\u{0614}',
    '\u{0615}',
    '\u{0616}',
    '\u{0617}',
    '\u{0657}',
    '\u{0658}',
    '\u{0659}',
    '\u{065A}',
    '\u{065B}',
    '\u{065D}',
    '\u{065E}',
    '\u{06D6}',
    '\u{06D7}',
    '\u{06D8}',
    '\u{06D9}',
    '\u{06DA}',
    '\u{06DB}',
    '\u{06DC}',
    '\u{06DF}',
    '\u{06E0}',
    '\u{06E1}',
    '\u{06E2}',
    '\u{06E4}',
    '\u{06E7}',
    '\u{06E8}',
    '\u{06EB}',
    '\u{06EC}',
    '\u{0730}',
    '\u{0732}',
    '\u{0733}',
    '\u{0735}',
    '\u{0736}',
    '\u{073A}',
    '\u{073D}',
    '\u{073F}',
    '\u{0740}',
    '\u{0741}',
    '\u{0743}',
    '\u{0745}',
    '\u{0747}',
    '\u{0749}',
    '\u{074A}',
    '\u{07EB}',
    '\u{07EC}',
    '\u{07ED}',
    '\u{07EE}',
    '\u{07EF}',
    '\u{07F0}',
    '\u{07F1}',
    '\u{07F3}',
    '\u{0816}',
    '\u{0817}',
    '\u{0818}',
    '\u{0819}',
    '\u{081B}',
    '\u{081C}',
    '\u{081D}',
    '\u{081E}',
    '\u{081F}',
    '\u{0820}',
    '\u{0821}',
    '\u{0822}',
    '\u{0823}',
    '\u{0825}',
    '\u{0826}',
    '\u{0827}',
    '\u{0829}',
    '\u{082A}',
    '\u{082B}',
    '\u{082C}',
    '\u{082D}',
    '\u{0951}',
    '\u{0953}',
    '\u{0954}',
    '\u{0F82}',
    '\u{0F83}',
    '\u{0F86}',
    '\u{0F87}',
    '\u{135D}',
    '\u{135E}',
    '\u{135F}',
    '\u{17DD}',
    '\u{193A}',
    '\u{1A17}',
    '\u{1A75}',
    '\u{1A76}',
    '\u{1A77}',
    '\u{1A78}',
    '\u{1A79}',
    '\u{1A7A}',
    '\u{1A7B}',
    '\u{1A7C}',
    '\u{1B6B}',
    '\u{1B6D}',
    '\u{1B6E}',
    '\u{1B6F}',
    '\u{1B70}',
    '\u{1B71}',
    '\u{1B72}',
    '\u{1B73}',
    '\u{1CD0}',
    '\u{1CD1}',
    '\u{1CD2}',
    '\u{1CDA}',
    '\u{1CDB}',
    '\u{1CE0}',
    '\u{1DC0}',
    '\u{1DC1}',
    '\u{1DC3}',
    '\u{1DC4}',
    '\u{1DC5}',
    '\u{1DC6}',
    '\u{1DC7}',
    '\u{1DC8}',
    '\u{1DC9}',
    '\u{1DCB}',
    '\u{1DCC}',
    '\u{1DD1}',
    '\u{1DD2}',
    '\u{1DD3}',
    '\u{1DD4}',
    '\u{1DD5}',
    '\u{1DD6}',
    '\u{1DD7}',
    '\u{1DD8}',
    '\u{1DD9}',
    '\u{1DDA}',
    '\u{1DDB}',
    '\u{1DDC}',
    '\u{1DDD}',
    '\u{1DDE}',
    '\u{1DDF}',
    '\u{1DE0}',
    '\u{1DE1}',
    '\u{1DE2}',
    '\u{1DE3}',
    '\u{1DE4}',
    '\u{1DE5}',
    '\u{1DE6}',
    '\u{1DFE}',
    '\u{20D0}',
    '\u{20D1}',
    '\u{20D4}',
    '\u{20D5}',
    '\u{20D6}',
    '\u{20D7}',
    '\u{20DB}',
    '\u{20DC}',
    '\u{20E1}',
    '\u{20E7}',
    '\u{20E9}',
    '\u{20F0}',
    '\u{2CEF}',
    '\u{2CF0}',
    '\u{2CF1}',
    '\u{2DE0}',
    '\u{2DE1}',
    '\u{2DE2}',
    '\u{2DE3}',
    '\u{2DE4}',
    '\u{2DE5}',
    '\u{2DE6}',
    '\u{2DE7}',
    '\u{2DE8}',
    '\u{2DE9}',
    '\u{2DEA}',
    '\u{2DEB}',
    '\u{2DEC}',
    '\u{2DED}',
    '\u{2DEE}',
    '\u{2DEF}',
    '\u{2DF0}',
    '\u{2DF1}',
    '\u{2DF2}',
    '\u{2DF3}',
    '\u{2DF4}',
    '\u{2DF5}',
    '\u{2DF6}',
    '\u{2DF7}',
    '\u{2DF8}',
    '\u{2DF9}',
    '\u{2DFA}',
    '\u{2DFB}',
    '\u{2DFC}',
    '\u{2DFD}',
    '\u{2DFE}',
    '\u{2DFF}',
    '\u{A66F}',
    '\u{A67C}',
    '\u{A67D}',
    '\u{A6F0}',
    '\u{A6F1}',
    '\u{A8E0}',
    '\u{A8E1}',
    '\u{A8E2}',
    '\u{A8E3}',
    '\u{A8E4}',
    '\u{A8E5}',
    '\u{A8E6}',
    '\u{A8E7}',
    '\u{A8E8}',
    '\u{A8E9}',
    '\u{A8EA}',
    '\u{A8EB}',
    '\u{A8EC}',
    '\u{A8ED}',
    '\u{A8EE}',
    '\u{A8EF}',
    '\u{A8F0}',
    '\u{A8F1}',
    '\u{AAB0}',
    '\u{AAB2}',
    '\u{AAB3}',
    '\u{AAB7}',
    '\u{AAB8}',
    '\u{AABE}',
    '\u{AABF}',
    '\u{AAC1}',
    '\u{FE20}',
    '\u{FE21}',
    '\u{FE22}',
    '\u{FE23}',
    '\u{FE24}',
    '\u{FE25}',
    '\u{FE26}',
    '\u{10A0F}',
    '\u{10A38}',
    '\u{1D185}',
    '\u{1D186}',
    '\u{1D187}',
    '\u{1D188}',
    '\u{1D189}',
    '\u{1D1AA}',
    '\u{1D1AB}',
    '\u{1D1AC}',
    '\u{1D1AD}',
    '\u{1D242}',
    '\u{1D243}',
    '\u{1D244}',
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum When {
    Always,
    Never,
    #[default]
    Auto,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalCaps {
    pub color: bool,
    pub images: bool,
    pub tmux: bool,
    pub columns: usize,
    pub cell_width: usize,
    pub cell_height: usize,
    pub next_image_id: u32,
}

impl Default for TerminalCaps {
    fn default() -> Self {
        Self {
            color: false,
            images: false,
            tmux: false,
            columns: 80,
            cell_width: 10,
            cell_height: 20,
            next_image_id: initial_image_seed(),
        }
    }
}

impl TerminalCaps {
    #[must_use]
    pub fn detect(color: When, images: When, stdout_is_tty: bool) -> Self {
        Self::detect_with(
            color,
            images,
            stdout_is_tty,
            |name| std::env::var(name).ok(),
            run_tmux_query,
        )
    }

    pub fn detect_with<FEnv, FTmux>(
        color: When,
        images: When,
        stdout_is_tty: bool,
        mut env_var: FEnv,
        mut tmux_query: FTmux,
    ) -> Self
    where
        FEnv: FnMut(&str) -> Option<String>,
        FTmux: FnMut(&[&str]) -> String,
    {
        let term = env_var("TERM").unwrap_or_default();
        let term_program = env_var("TERM_PROGRAM").unwrap_or_default();
        let kitty_window_id = env_var("KITTY_WINDOW_ID").unwrap_or_default();
        let tmux = env_var("TMUX").is_some_and(|v| !v.is_empty());

        let color_enabled = match color {
            When::Always => true,
            When::Never => false,
            When::Auto => stdout_is_tty && term != "dumb",
        };

        let images_enabled = match images {
            When::Always => true,
            When::Never => false,
            When::Auto => {
                if !stdout_is_tty {
                    false
                } else if tmux {
                    let passthrough = tmux_query(&["show-options", "-Apv", "allow-passthrough"]);
                    let client_term = tmux_query(&["display-message", "-p", "#{client_termname}"]);
                    (passthrough == "on" || passthrough == "all") && is_kitty_term(&client_term)
                } else {
                    !kitty_window_id.is_empty() || is_kitty_term(&term) || term_program == "ghostty"
                }
            }
        };

        let columns = if stdout_is_tty {
            env_var("COLUMNS")
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&c| c > 0)
                .unwrap_or(80)
        } else {
            80
        };

        Self {
            color: color_enabled,
            images: images_enabled,
            tmux,
            columns,
            cell_width: 10,
            cell_height: 20,
            next_image_id: initial_image_seed(),
        }
    }

    pub(crate) fn allocate_image_id(&mut self) -> u32 {
        let id = (self.next_image_id % MAX_IMAGE_ID) + 1;
        self.next_image_id = id;
        id
    }
}

fn initial_image_seed() -> u32 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| (d.subsec_nanos() % MAX_IMAGE_ID) + 1)
}

fn is_kitty_term(term: &str) -> bool {
    term == "xterm-kitty" || term == "xterm-ghostty"
}

fn run_tmux_query(args: &[&str]) -> String {
    Command::new("tmux")
        .args(args)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        .unwrap_or_default()
}

#[must_use]
pub fn paint(color_enabled: bool, code: &str, text: &str) -> String {
    if !color_enabled {
        return text.to_owned();
    }
    format!("\x1b[{code}m\x1b[K{text}\x1b[m\x1b[K")
}

fn tmux_passthrough(escape: &str) -> String {
    let mut out = String::with_capacity(escape.len() + 16);
    out.push_str("\x1bPtmux;");
    for ch in escape.chars() {
        if ch == '\x1b' {
            out.push('\x1b');
        }
        out.push(ch);
    }
    out.push_str("\x1b\\");
    out
}

pub fn render_image(
    caps: &mut TerminalCaps,
    image: &DecodedImage,
    requested_rows: usize,
    codec: &dyn ImageCodec,
) -> std::result::Result<Vec<u8>, String> {
    let aspect = f64::from(image.width) / f64::from(image.height);
    let cell_w = caps.cell_width.max(1);
    let cell_h = caps.cell_height.max(1);
    let max_cols = caps.columns.max(1);

    let mut rows = requested_rows.max(1);
    let mut columns = ((rows as f64) * (cell_h as f64) * aspect / (cell_w as f64))
        .round()
        .max(1.0) as usize;
    if columns > max_cols {
        columns = max_cols;
        rows = ((columns as f64) * (cell_w as f64) / aspect / (cell_h as f64))
            .round()
            .max(1.0) as usize;
    }
    if caps.tmux {
        columns = columns.min(DIACRITICS.len());
        rows = rows.min(DIACRITICS.len());
    }

    let thumb_w = u32::try_from(columns.saturating_mul(cell_w)).unwrap_or(u32::MAX);
    let thumb_h = u32::try_from(rows.saturating_mul(cell_h)).unwrap_or(u32::MAX);
    let thumb = codec.resize(image, thumb_w.max(1), thumb_h.max(1))?;

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(6));
    encoder
        .write_all(&thumb.rgb)
        .map_err(|e| format!("zlib write failed: {e}"))?;
    let compressed = encoder
        .finish()
        .map_err(|e| format!("zlib finish failed: {e}"))?;
    let payload = STANDARD.encode(&compressed);

    let id = caps.allocate_image_id();
    let control = if caps.tmux {
        format!(
            "a=T,q=2,f=24,o=z,s={},v={},c={},r={},U=1,i={id}",
            thumb.width, thumb.height, columns, rows
        )
    } else {
        format!(
            "a=T,q=2,f=24,o=z,s={},v={},c={},r={},C=1",
            thumb.width, thumb.height, columns, rows
        )
    };

    let mut transmit = String::new();
    if payload.is_empty() {
        let chunk = format!("\x1b_G{control},m=0;\x1b\\");
        if caps.tmux {
            transmit.push_str(&tmux_passthrough(&chunk));
        } else {
            transmit.push_str(&chunk);
        }
    } else {
        let bytes = payload.as_bytes();
        let total = bytes.len();
        let mut offset = 0usize;
        while offset < total {
            let end = (offset + CHUNK_SIZE).min(total);
            let more = usize::from(end < total);
            let slice = &payload[offset..end];
            let mut chunk = String::new();
            chunk.push_str("\x1b_G");
            if offset == 0 {
                chunk.push_str(&control);
                chunk.push(',');
            }
            let _ = write!(chunk, "m={more};{slice}\x1b\\");
            if caps.tmux {
                transmit.push_str(&tmux_passthrough(&chunk));
            } else {
                transmit.push_str(&chunk);
            }
            offset = end;
        }
    }

    let mut out = String::new();
    if !caps.tmux {
        for _ in 0..rows {
            out.push('\n');
        }
        let _ = write!(out, "\x1b[{rows}A\r{transmit}\x1b[{rows}B");
        return Ok(out.into_bytes());
    }

    out.push_str(&transmit);
    let r = (id >> 16) & 255;
    let g = (id >> 8) & 255;
    let b = id & 255;
    for &row_diacritic in &DIACRITICS[..rows] {
        let _ = write!(out, "\x1b[38;2;{r};{g};{b}m");
        for &col_diacritic in &DIACRITICS[..columns] {
            out.push(PLACEHOLDER);
            out.push(row_diacritic);
            out.push(col_diacritic);
        }
        out.push_str("\x1b[39m\n");
    }
    Ok(out.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diacritics_table_has_297_unique_entries() {
        assert_eq!(DIACRITICS.len(), 297);
        assert_eq!(DIACRITICS[0], '\u{0305}');
        assert_eq!(DIACRITICS[1], '\u{030D}');
        assert_eq!(DIACRITICS[3], '\u{0310}');
        assert_eq!(DIACRITICS[296], '\u{1D244}');
    }

    #[test]
    fn detects_direct_kitty_and_tmux_and_dumb_term() {
        let direct = TerminalCaps::detect_with(
            When::Auto,
            When::Auto,
            true,
            |k| match k {
                "TERM" => Some("xterm-kitty".into()),
                "COLUMNS" => Some("120".into()),
                _ => None,
            },
            |_| String::new(),
        );
        assert!(direct.color);
        assert!(direct.images);
        assert!(!direct.tmux);
        assert_eq!(direct.columns, 120);

        let dumb = TerminalCaps::detect_with(
            When::Auto,
            When::Auto,
            true,
            |k| match k {
                "TERM" => Some("dumb".into()),
                _ => None,
            },
            |_| String::new(),
        );
        assert!(!dumb.color);
        assert!(!dumb.images);

        let tmux_ok = TerminalCaps::detect_with(
            When::Auto,
            When::Auto,
            true,
            |k| match k {
                "TMUX" => Some("/tmp/tmux-1000/default,1,0".into()),
                "TERM" => Some("tmux-256color".into()),
                _ => None,
            },
            |args| {
                if args.contains(&"allow-passthrough") {
                    "on".into()
                } else {
                    "xterm-ghostty".into()
                }
            },
        );
        assert!(tmux_ok.tmux);
        assert!(tmux_ok.images);

        let tmux_off = TerminalCaps::detect_with(
            When::Auto,
            When::Auto,
            true,
            |k| match k {
                "TMUX" => Some("1".into()),
                _ => None,
            },
            |args| {
                if args.contains(&"allow-passthrough") {
                    "off".into()
                } else {
                    "xterm-kitty".into()
                }
            },
        );
        assert!(tmux_off.tmux);
        assert!(!tmux_off.images);

        let ghostty = TerminalCaps::detect_with(
            When::Auto,
            When::Auto,
            true,
            |k| match k {
                "TERM" => Some("xterm-256color".into()),
                "TERM_PROGRAM" => Some("ghostty".into()),
                "TMUX" => Some(String::new()),
                _ => None,
            },
            |_| String::new(),
        );
        assert!(ghostty.color);
        assert!(ghostty.images);
        assert!(!ghostty.tmux);
    }

    struct RecordingResizeCodec {
        resized_to: std::cell::Cell<(u32, u32)>,
    }

    impl ImageCodec for RecordingResizeCodec {
        fn decode_file(
            &self,
            _path: &std::path::Path,
        ) -> std::result::Result<DecodedImage, String> {
            Err("unused".into())
        }

        fn decode_bytes(&self, _bytes: &[u8]) -> std::result::Result<DecodedImage, String> {
            Err("unused".into())
        }

        fn resize(
            &self,
            _image: &DecodedImage,
            width: u32,
            height: u32,
        ) -> std::result::Result<DecodedImage, String> {
            self.resized_to.set((width, height));
            DecodedImage::new(1, 1, vec![10, 20, 30]).ok_or_else(|| "invalid".into())
        }
    }

    #[test]
    fn clamps_tmux_placeholder_grid_to_297_rows_and_cols() {
        let mut caps = TerminalCaps {
            color: false,
            images: true,
            tmux: true,
            columns: 600,
            cell_width: 10,
            cell_height: 20,
            next_image_id: 7,
        };
        let image = DecodedImage::new(64, 64, vec![128; 64 * 64 * 3]).expect("decoded");
        let codec = RecordingResizeCodec {
            resized_to: std::cell::Cell::new((0, 0)),
        };

        let rendered = render_image(&mut caps, &image, 350, &codec).expect("render");
        assert_eq!(codec.resized_to.get(), (2970, 5940));

        let text = String::from_utf8(rendered).expect("utf8");
        assert!(text.contains(",c=297,r=297,U=1,i=8"));
        let grid_lines: Vec<&str> = text.lines().collect();
        assert_eq!(grid_lines.len(), 297);
        for line in grid_lines {
            assert_eq!(line.matches(PLACEHOLDER).count(), 297);
        }
    }
}
