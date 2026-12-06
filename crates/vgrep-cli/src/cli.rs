use std::ffi::OsString;
use std::path::PathBuf;

use clap::{Arg, ArgAction, Command};
use globset::GlobBuilder;
use vgrep_core::{ModelPreset, SortOrder};

use crate::backend::WalkConfig;
use crate::terminal::When;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ListMode {
    #[default]
    None,
    Matches,
    NonMatches,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExecutionMode {
    #[default]
    Search,
    Index,
    FetchModel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputConfig {
    pub show_score: bool,
    pub with_filename: bool,
    pub null: bool,
    pub list_mode: ListMode,
    pub color: When,
    pub images: When,
    pub rows: usize,
    pub sort: SortOrder,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            show_score: false,
            with_filename: true,
            null: false,
            list_mode: ListMode::None,
            color: When::Auto,
            images: When::Auto,
            rows: 8,
            sort: SortOrder::Score,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiagnosticConfig {
    pub quiet: bool,
    pub no_messages: bool,
    pub json: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OcrConfig {
    pub enabled: bool,
    pub fixed_strings: bool,
    pub ignore_case: bool,
}

impl Default for OcrConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            fixed_strings: false,
            ignore_case: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CliArgs {
    pub mode: ExecutionMode,
    pub ocr: OcrConfig,
    pub model: Option<ModelPreset>,
    pub patterns: Vec<String>,
    pub pattern_files: Vec<PathBuf>,
    pub like: Option<PathBuf>,
    pub paths: Vec<PathBuf>,
    pub threshold: Option<f32>,
    pub invert: bool,
    pub max_count: Option<usize>,
    pub count: bool,
    pub no_index: bool,
    pub threads: usize,
    pub output: OutputConfig,
    pub diagnostics: DiagnosticConfig,
    pub walk: WalkConfig,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CliAction {
    Help(String),
    Version(String),
    ListModels,
    Run(Box<CliArgs>),
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1))
}

fn usage_error(message: &str) -> String {
    if message.is_empty() {
        "Usage: vgrep [OPTION]... PATTERN [FILE]...\nTry 'vgrep --help' for more information.\n"
            .to_owned()
    } else {
        format!(
            "vgrep: {message}\nUsage: vgrep [OPTION]... PATTERN [FILE]...\nTry 'vgrep --help' for more information.\n"
        )
    }
}

fn format_clap_error(err: &clap::Error) -> String {
    let rendered = err.to_string();
    let first_line = rendered.lines().next().unwrap_or("invalid usage");
    let cleaned = first_line.strip_prefix("error: ").unwrap_or(first_line);
    let msg = if cleaned.contains("a value is required for") {
        format!("option requires an argument ({cleaned})")
    } else {
        cleaned.to_owned()
    };
    usage_error(&msg)
}

fn parse_finite_f32(raw: &str) -> std::result::Result<f32, String> {
    let value: f32 = raw
        .parse()
        .map_err(|_| format!("invalid threshold: '{raw}'"))?;
    if !value.is_finite() {
        return Err(format!("invalid threshold: '{raw}'"));
    }
    Ok(value)
}

fn parse_nonnegative_usize(raw: &str) -> std::result::Result<usize, String> {
    raw.parse::<usize>()
        .map_err(|_| format!("invalid count: '{raw}'"))
}

fn parse_positive_usize(raw: &str) -> std::result::Result<usize, String> {
    let value: usize = raw
        .parse()
        .map_err(|_| format!("invalid positive integer: '{raw}'"))?;
    if value == 0 {
        return Err(format!("value must be at least 1: '{raw}'"));
    }
    Ok(value)
}

fn parse_color_when(raw: &str) -> std::result::Result<When, String> {
    match raw {
        "always" | "yes" | "force" => Ok(When::Always),
        "never" | "no" | "none" => Ok(When::Never),
        "auto" | "tty" | "if-tty" => Ok(When::Auto),
        _ => Err(format!("invalid argument '{raw}' for '--color'")),
    }
}

fn parse_images_when(raw: &str) -> std::result::Result<When, String> {
    match raw {
        "always" | "yes" | "force" | "kitty" => Ok(When::Always),
        "never" | "no" | "none" => Ok(When::Never),
        "auto" | "tty" | "if-tty" => Ok(When::Auto),
        _ => Err(format!("invalid argument '{raw}' for '--images'")),
    }
}

fn parse_sort_order(raw: &str) -> std::result::Result<SortOrder, String> {
    match raw {
        "score" => Ok(SortOrder::Score),
        "path" => Ok(SortOrder::Path),
        "none" => Ok(SortOrder::None),
        _ => Err(format!("invalid argument '{raw}' for '--sort'")),
    }
}

fn parse_glob_pattern(raw: &str) -> std::result::Result<String, String> {
    GlobBuilder::new(raw)
        .literal_separator(false)
        .build()
        .map_err(|e| format!("invalid glob pattern '{raw}': {e}"))?;
    Ok(raw.to_owned())
}

fn add_pattern_args(cmd: Command) -> Command {
    cmd.arg(
        Arg::new("regexp")
            .short('e')
            .long("regexp")
            .value_name("PATTERN")
            .action(ArgAction::Append)
            .allow_hyphen_values(true),
    )
    .arg(
        Arg::new("file")
            .short('f')
            .long("file")
            .value_name("FILE")
            .action(ArgAction::Append)
            .allow_hyphen_values(true)
            .value_parser(clap::value_parser!(PathBuf)),
    )
    .arg(
        Arg::new("like")
            .long("like")
            .value_name("FILE")
            .allow_hyphen_values(true)
            .value_parser(clap::value_parser!(PathBuf))
            .overrides_with("like")
            .conflicts_with_all(["regexp", "file"]),
    )
    .arg(
        Arg::new("threshold")
            .short('t')
            .long("threshold")
            .value_name("SCORE")
            .allow_hyphen_values(true)
            .value_parser(parse_finite_f32)
            .overrides_with("threshold"),
    )
    .arg(
        Arg::new("invert")
            .short('v')
            .long("invert-match")
            .action(ArgAction::SetTrue)
            .overrides_with("invert"),
    )
    .arg(
        Arg::new("ocr")
            .long("ocr")
            .action(ArgAction::SetTrue)
            .overrides_with("ocr")
            .conflicts_with_all(["like", "threshold"]),
    )
    .arg(
        Arg::new("fixed_strings")
            .short('F')
            .long("fixed-strings")
            .action(ArgAction::SetTrue)
            .overrides_with("fixed_strings"),
    )
    .arg(
        Arg::new("ignore_case")
            .short('i')
            .long("ignore-case")
            .action(ArgAction::SetTrue)
            .overrides_with_all(["ignore_case", "no_ignore_case"]),
    )
    .arg(
        Arg::new("no_ignore_case")
            .long("no-ignore-case")
            .action(ArgAction::SetTrue)
            .overrides_with_all(["no_ignore_case", "ignore_case"]),
    )
}

fn add_output_args(cmd: Command) -> Command {
    cmd.arg(
        Arg::new("max_count")
            .short('m')
            .long("max-count")
            .value_name("NUM")
            .allow_hyphen_values(true)
            .value_parser(parse_nonnegative_usize)
            .overrides_with("max_count"),
    )
    .arg(
        Arg::new("score")
            .short('n')
            .long("line-number")
            .visible_alias("score")
            .action(ArgAction::SetTrue)
            .overrides_with("score"),
    )
    .arg(
        Arg::new("with_filename")
            .short('H')
            .long("with-filename")
            .action(ArgAction::SetTrue)
            .overrides_with_all(["with_filename", "no_filename"]),
    )
    .arg(
        Arg::new("no_filename")
            .short('h')
            .long("no-filename")
            .action(ArgAction::SetTrue)
            .overrides_with_all(["no_filename", "with_filename"]),
    )
    .arg(
        Arg::new("files_with_matches")
            .short('l')
            .long("files-with-matches")
            .action(ArgAction::SetTrue)
            .overrides_with_all(["files_with_matches", "files_without_match"]),
    )
    .arg(
        Arg::new("files_without_match")
            .short('L')
            .long("files-without-match")
            .action(ArgAction::SetTrue)
            .overrides_with_all(["files_without_match", "files_with_matches"]),
    )
    .arg(
        Arg::new("count")
            .short('c')
            .long("count")
            .action(ArgAction::SetTrue)
            .overrides_with("count"),
    )
    .arg(
        Arg::new("quiet")
            .short('q')
            .long("quiet")
            .visible_alias("silent")
            .action(ArgAction::SetTrue)
            .overrides_with("quiet"),
    )
    .arg(
        Arg::new("no_messages")
            .short('s')
            .long("no-messages")
            .action(ArgAction::SetTrue)
            .overrides_with("no_messages"),
    )
    .arg(
        Arg::new("null")
            .short('Z')
            .long("null")
            .action(ArgAction::SetTrue)
            .overrides_with("null"),
    )
}

fn add_terminal_args(cmd: Command) -> Command {
    cmd.arg(
        Arg::new("color")
            .long("color")
            .visible_alias("colour")
            .value_name("WHEN")
            .num_args(0..=1)
            .require_equals(true)
            .default_missing_value("auto")
            .value_parser(parse_color_when)
            .overrides_with("color"),
    )
    .arg(
        Arg::new("images")
            .long("images")
            .value_name("WHEN")
            .num_args(0..=1)
            .require_equals(true)
            .default_missing_value("always")
            .value_parser(parse_images_when)
            .overrides_with("images"),
    )
    .arg(
        Arg::new("rows")
            .long("rows")
            .value_name("NUM")
            .allow_hyphen_values(true)
            .value_parser(parse_positive_usize)
            .overrides_with("rows"),
    )
    .arg(
        Arg::new("sort")
            .long("sort")
            .value_name("KEY")
            .value_parser(parse_sort_order)
            .overrides_with("sort"),
    )
    .arg(
        Arg::new("json")
            .long("json")
            .action(ArgAction::SetTrue)
            .overrides_with("json"),
    )
}

fn add_file_and_index_args(cmd: Command) -> Command {
    cmd.arg(
        Arg::new("recursive")
            .short('r')
            .long("recursive")
            .action(ArgAction::SetTrue)
            .overrides_with("recursive"),
    )
    .arg(
        Arg::new("dereference_recursive")
            .short('R')
            .long("dereference-recursive")
            .action(ArgAction::SetTrue)
            .overrides_with("dereference_recursive"),
    )
    .arg(
        Arg::new("include")
            .long("include")
            .value_name("GLOB")
            .action(ArgAction::Append)
            .value_parser(parse_glob_pattern),
    )
    .arg(
        Arg::new("exclude")
            .long("exclude")
            .value_name("GLOB")
            .action(ArgAction::Append)
            .value_parser(parse_glob_pattern),
    )
    .arg(
        Arg::new("exclude_dir")
            .long("exclude-dir")
            .value_name("GLOB")
            .action(ArgAction::Append)
            .value_parser(parse_glob_pattern),
    )
    .arg(
        Arg::new("index_only")
            .long("index")
            .action(ArgAction::SetTrue)
            .overrides_with("index_only"),
    )
    .arg(
        Arg::new("no_index")
            .long("no-index")
            .action(ArgAction::SetTrue)
            .overrides_with("no_index"),
    )
    .arg(
        Arg::new("fetch_model")
            .long("fetch-model")
            .action(ArgAction::SetTrue)
            .overrides_with("fetch_model"),
    )
    .arg(
        Arg::new("model")
            .long("model")
            .value_name("NAME")
            .value_parser(|raw: &str| ModelPreset::parse(raw).map_err(|e| e.to_string()))
            .overrides_with("model"),
    )
    .arg(
        Arg::new("list_models")
            .long("list-models")
            .action(ArgAction::SetTrue)
            .overrides_with("list_models"),
    )
    .arg(
        Arg::new("threads")
            .short('j')
            .long("threads")
            .value_name("NUM")
            .allow_hyphen_values(true)
            .value_parser(parse_positive_usize)
            .overrides_with("threads"),
    )
}

fn build_command() -> Command {
    let cmd = Command::new("vgrep")
        .disable_help_flag(true)
        .disable_version_flag(true)
        .arg(
            Arg::new("help")
                .long("help")
                .action(ArgAction::SetTrue)
                .overrides_with("help"),
        )
        .arg(
            Arg::new("version")
                .short('V')
                .long("version")
                .action(ArgAction::SetTrue)
                .overrides_with("version"),
        )
        .arg(Arg::new("positionals").num_args(0..).value_name("ARGS"));
    add_file_and_index_args(add_terminal_args(add_output_args(add_pattern_args(cmd))))
}

#[must_use]
pub fn help_text() -> String {
    "\
Usage: vgrep [OPTION]... PATTERN [FILE]...
Search images for PATTERN, a description in plain words.
Example: vgrep -r 'a dog on a beach' ~/Pictures

Pattern selection:
  -e, --regexp=PATTERN      use PATTERN; repeat to match any of several
  -f, --file=FILE           take patterns from FILE, one per line
      --like=FILE           search for images similar to FILE
      --ocr                 extract and search text inside images using pure-Rust OCR
  -F, --fixed-strings       interpret OCR patterns as literal strings
  -t, --threshold=SCORE     similarity needed to match (model default if omitted)
  -v, --invert-match        select images that do not match
  -i, --ignore-case         ignore case distinctions (default; use --no-ignore-case in --ocr)

Output control:
  -m, --max-count=NUM       show at most NUM images
  -n, --line-number         print each image's score (also --score)
  -H, --with-filename       print the file name with each match (default)
  -h, --no-filename         show images without file names
  -l, --files-with-matches  print only the names of matching files
  -L, --files-without-match print only the names of images that do not match
  -c, --count               print only the number of matching images
  -q, --quiet, --silent     print nothing; exit 0 if any image matches
  -s, --no-messages         suppress error messages
  -Z, --null                print a NUL byte after each file name
      --color[=WHEN]        colour file names; WHEN is 'always', 'never' or 'auto'
      --images[=WHEN]       draw matches inline with the kitty graphics protocol
      --rows=NUM            image height in terminal rows (default 8)
      --sort=KEY            order by 'score' (default), 'path' or 'none'
      --json                emit structured JSON report

File selection:
  -r, --recursive           search directories recursively
  -R, --dereference-recursive  likewise, following all symbolic links
      --include=GLOB        search only files whose base name matches GLOB
      --exclude=GLOB        skip files whose base name matches GLOB
      --exclude-dir=GLOB    skip directories whose base name matches GLOB

Index and model:
      --model=NAME          select model: 'siglip2' (default) or 'tinyclip' (or $VGREP_MODEL)
      --list-models         list available models and download status, then exit
      --index               index FILEs without searching
      --no-index            neither read nor write the index
      --fetch-model         download the selected model and exit
  -j, --threads=NUM         image decoding threads (default: half the cores)
  -V, --version             print version information and exit
      --help                display this help text and exit

With no FILE, search the working directory recursively, or the image on
standard input if it is a pipe. Embeddings are cached under $VGREP_HOME
(default ~/.cache/vgrep). Exit status is 0 if an image matched, 1 if none
did, and 2 if an error occurred.
"
    .to_owned()
}

fn extract_walk_config(matches: &clap::ArgMatches) -> WalkConfig {
    let dereference = matches.get_flag("dereference_recursive");
    let recursive = matches.get_flag("recursive") || dereference;
    WalkConfig {
        recursive,
        dereference,
        include: matches
            .get_many::<String>("include")
            .map(|vals| vals.cloned().collect())
            .unwrap_or_default(),
        exclude: matches
            .get_many::<String>("exclude")
            .map(|vals| vals.cloned().collect())
            .unwrap_or_default(),
        exclude_dir: matches
            .get_many::<String>("exclude_dir")
            .map(|vals| vals.cloned().collect())
            .unwrap_or_default(),
    }
}

fn extract_cli_args(matches: &clap::ArgMatches) -> std::result::Result<CliArgs, String> {
    let mut patterns: Vec<String> = matches
        .get_many::<String>("regexp")
        .map(|vals| vals.cloned().collect())
        .unwrap_or_default();
    let pattern_files: Vec<PathBuf> = matches
        .get_many::<PathBuf>("file")
        .map(|vals| vals.cloned().collect())
        .unwrap_or_default();
    let like = matches.get_one::<PathBuf>("like").cloned();

    let mode = if matches.get_flag("fetch_model") {
        ExecutionMode::FetchModel
    } else if matches.get_flag("index_only") {
        ExecutionMode::Index
    } else {
        ExecutionMode::Search
    };

    let mut positionals: Vec<String> = matches
        .get_many::<String>("positionals")
        .map(|vals| vals.cloned().collect())
        .unwrap_or_default();

    let needs_positional_pattern = patterns.is_empty()
        && pattern_files.is_empty()
        && like.is_none()
        && mode == ExecutionMode::Search;

    if needs_positional_pattern {
        if positionals.is_empty() {
            return Err(usage_error(""));
        }
        patterns.push(positionals.remove(0));
    }

    let paths: Vec<PathBuf> = positionals.into_iter().map(PathBuf::from).collect();
    let list_mode = if matches.get_flag("files_with_matches") {
        ListMode::Matches
    } else if matches.get_flag("files_without_match") {
        ListMode::NonMatches
    } else {
        ListMode::None
    };

    Ok(CliArgs {
        mode,
        ocr: OcrConfig {
            enabled: matches.get_flag("ocr"),
            fixed_strings: matches.get_flag("fixed_strings"),
            ignore_case: !matches.get_flag("no_ignore_case"),
        },
        model: matches.get_one::<ModelPreset>("model").copied(),
        patterns,
        pattern_files,
        like,
        paths,
        threshold: matches.get_one::<f32>("threshold").copied(),
        invert: matches.get_flag("invert"),
        max_count: matches.get_one::<usize>("max_count").copied(),
        count: matches.get_flag("count"),
        no_index: matches.get_flag("no_index"),
        threads: matches
            .get_one::<usize>("threads")
            .copied()
            .unwrap_or_else(default_threads),
        output: OutputConfig {
            show_score: matches.get_flag("score"),
            with_filename: !matches.get_flag("no_filename"),
            null: matches.get_flag("null"),
            list_mode,
            color: matches
                .get_one::<When>("color")
                .copied()
                .unwrap_or(When::Auto),
            images: matches
                .get_one::<When>("images")
                .copied()
                .unwrap_or(When::Auto),
            rows: matches.get_one::<usize>("rows").copied().unwrap_or(8),
            sort: matches
                .get_one::<SortOrder>("sort")
                .copied()
                .unwrap_or(SortOrder::Score),
        },
        diagnostics: DiagnosticConfig {
            quiet: matches.get_flag("quiet"),
            no_messages: matches.get_flag("no_messages"),
            json: matches.get_flag("json"),
        },
        walk: extract_walk_config(matches),
    })
}

pub fn parse_args<I, T>(args: I) -> std::result::Result<CliAction, String>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let matches = build_command()
        .try_get_matches_from(args)
        .map_err(|e| format_clap_error(&e))?;

    if matches.get_flag("help") {
        return Ok(CliAction::Help(help_text()));
    }
    if matches.get_flag("version") {
        return Ok(CliAction::Version(format!(
            "vgrep {}\n",
            vgrep_core::VERSION
        )));
    }
    if matches.get_flag("list_models") {
        return Ok(CliAction::ListModels);
    }

    extract_cli_args(&matches).map(|parsed| CliAction::Run(Box::new(parsed)))
}
