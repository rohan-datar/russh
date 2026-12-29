//! Differential property tests comparing `russh-config` against OpenSSH's
//! `ssh -G -F <file> <alias>`.
//!
//! Each generated config is written to a temporary file and evaluated with
//! `-o CanonicalizeHostname=no`, `LC_ALL=C`, and `LANG=C`. The generator only
//! emits safe, passive directives (never `Match exec`, shell commands, or
//! arbitrary `Include` paths).
//!
//! Adding a new directive to the comparison requires three steps:
//! 1. Add a variant to `Directive` and render it in `Directive::render`.
//! 2. Add a strategy arm in `arb_directive`.
//! 3. Parse the corresponding key in `OpenSshConfig` and compare it in `compare_configs`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use proptest::prelude::*;
use proptest::test_runner::{Config as ProptestConfig, FileFailurePersistence, TestRunner};
use russh_config::{AddKeysToAgent, Config, parse, parse_path};
use tempfile::NamedTempFile;

/// Caps spawned `ssh -G` processes per test binary run.
const MAX_SSH_INVOCATIONS: usize = 1000;
static SSH_INVOCATIONS: AtomicUsize = AtomicUsize::new(0);

const ALIASES: &[&str] = &[
    "web",
    "web1",
    "web2",
    "db",
    "app.prod",
    "app.stage",
    "api.prod",
    "bastion",
    "node-a",
];

const PATTERN_ATOMS: &[&str] = &[
    "*", "web", "web?", "web*", "*.prod", "app.*", "api.*", "db", "bastion", "node-?",
];

const HOSTNAMES: &[&str] = &[
    "original.test",
    "fallback.test",
    "alpha.example.test",
    "beta.example.test",
];

const USERS: &[&str] = &["alice", "bob", "carol", "deploy"];
const PORTS: &[u16] = &[22, 2222, 2200, 8022, 443];

const IDENTITY_FILES: &[&str] = &[
    "/tmp/russh-diff/id_a",
    "/tmp/russh-diff/id_b",
    "/tmp/russh-diff/id_c",
];

const KNOWN_HOSTS_FILES: &[&str] = &[
    "/tmp/russh-diff/known_hosts_a",
    "/tmp/russh-diff/known_hosts_b",
];

const PROXY_COMMANDS: &[&str] = &["nc %h %p", "ssh -W %h:%p bastion.example.test"];
const PROXY_JUMPS: &[&str] = &["jump1.example.test", "jump2.example.test"];

#[derive(Clone, Copy, Debug)]
enum QuoteStyle {
    None,
    Double,
}

#[derive(Clone, Copy, Debug)]
enum StrictHostKeyValue {
    Yes,
    No,
}

impl StrictHostKeyValue {
    fn as_str(self) -> &'static str {
        match self {
            Self::Yes => "yes",
            Self::No => "no",
        }
    }
}

#[derive(Clone, Debug)]
enum Directive {
    HostName(String),
    User(String),
    Port(u16),
    IdentityFile { path: String, quote: QuoteStyle },
    UserKnownHostsFile { path: String, quote: QuoteStyle },
    AddKeysToAgent(AddKeysToAgent),
    StrictHostKeyChecking(StrictHostKeyValue),
    ProxyCommand(String),
    ProxyJump(String),
}

impl Directive {
    fn render(&self) -> String {
        match self {
            Self::HostName(value) => format!("    HostName {value}"),
            Self::User(value) => format!("    User {value}"),
            Self::Port(value) => format!("    Port {value}"),
            Self::IdentityFile { path, quote } => {
                format!("    IdentityFile {}", format_path(path, *quote))
            }
            Self::UserKnownHostsFile { path, quote } => {
                format!("    UserKnownHostsFile {}", format_path(path, *quote))
            }
            Self::AddKeysToAgent(value) => {
                let text = match value {
                    AddKeysToAgent::Yes => "yes",
                    AddKeysToAgent::No => "no",
                    AddKeysToAgent::Confirm => "confirm",
                    AddKeysToAgent::Ask => "ask",
                };
                format!("    AddKeysToAgent {text}")
            }
            Self::StrictHostKeyChecking(value) => {
                format!("    StrictHostKeyChecking {}", value.as_str())
            }
            Self::ProxyCommand(value) => format!("    ProxyCommand {value}"),
            Self::ProxyJump(value) => format!("    ProxyJump {value}"),
        }
    }
}

fn format_path(path: &str, quote: QuoteStyle) -> String {
    match quote {
        QuoteStyle::None => path.to_string(),
        QuoteStyle::Double => format!("\"{path}\""),
    }
}

#[derive(Clone, Debug)]
struct PatternItem {
    negated: bool,
    atom: String,
}

impl PatternItem {
    fn render(&self) -> String {
        if self.negated {
            format!("!{}", self.atom)
        } else {
            self.atom.clone()
        }
    }
}

#[derive(Clone, Debug)]
struct HostBlock {
    patterns: Vec<PatternItem>,
    directives: Vec<Directive>,
}

#[derive(Clone, Debug)]
struct ConfigAst {
    blocks: Vec<HostBlock>,
}

impl ConfigAst {
    fn render(&self) -> String {
        let mut lines = Vec::new();
        for block in &self.blocks {
            let patterns = block
                .patterns
                .iter()
                .map(PatternItem::render)
                .collect::<Vec<_>>()
                .join(" ");
            lines.push(format!("Host {patterns}"));
            for directive in &block.directives {
                lines.push(directive.render());
            }
        }
        let mut rendered = lines.join("\n");
        rendered.push('\n');
        rendered
    }
}

#[derive(Clone, Debug)]
struct OpenSshConfig {
    hostname: String,
    user: String,
    port: u16,
    identity_files: Vec<String>,
    proxy_command: Option<String>,
    proxy_jump: Option<String>,
    add_keys_to_agent: String,
    user_known_hosts_file: String,
    strict_host_key_checking: String,
}

fn openssh_available() -> bool {
    Command::new("ssh")
        .arg("-V")
        .env("LC_ALL", "C")
        .env("LANG", "C")
        .output()
        .is_ok_and(|out| out.status.success())
}

fn run_ssh_g(config_text: &str, alias: &str) -> Result<OpenSshConfig, String> {
    let invocation = SSH_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
    if invocation >= MAX_SSH_INVOCATIONS {
        return Err(format!(
            "exceeded MAX_SSH_INVOCATIONS ({MAX_SSH_INVOCATIONS})"
        ));
    }

    let mut temp_file = NamedTempFile::new().map_err(|err| format!("tempfile: {err}"))?;
    temp_file
        .write_all(config_text.as_bytes())
        .map_err(|err| format!("write tempfile: {err}"))?;
    temp_file
        .flush()
        .map_err(|err| format!("flush tempfile: {err}"))?;

    let output = Command::new("ssh")
        .arg("-G")
        .arg("-F")
        .arg(temp_file.path())
        .arg("-o")
        .arg("CanonicalizeHostname=no")
        .arg("--")
        .arg(alias)
        .env("LC_ALL", "C")
        .env("LANG", "C")
        .output()
        .map_err(|err| format!("spawn ssh: {err}"))?;

    if !output.status.success() {
        return Err(format!(
            "ssh -G exited {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut scalars: BTreeMap<String, String> = BTreeMap::new();
    let mut identity_files = Vec::new();

    for line in stdout.lines() {
        if let Some((key, value)) = line.split_once(' ') {
            if key == "identityfile" {
                identity_files.push(value.to_string());
            } else {
                scalars
                    .entry(key.to_string())
                    .or_insert_with(|| value.to_string());
            }
        }
    }

    let port = scalars
        .get("port")
        .ok_or_else(|| "missing port in ssh -G output".to_string())?
        .parse::<u16>()
        .map_err(|err| format!("invalid port in ssh -G output: {err}"))?;

    Ok(OpenSshConfig {
        hostname: scalars.get("hostname").cloned().unwrap_or_default(),
        user: scalars.get("user").cloned().unwrap_or_default(),
        port,
        identity_files,
        proxy_command: scalars.get("proxycommand").cloned(),
        proxy_jump: scalars.get("proxyjump").cloned(),
        add_keys_to_agent: scalars.get("addkeystoagent").cloned().unwrap_or_default(),
        user_known_hosts_file: scalars
            .get("userknownhostsfile")
            .cloned()
            .unwrap_or_default(),
        strict_host_key_checking: scalars
            .get("stricthostkeychecking")
            .cloned()
            .unwrap_or_default(),
    })
}

/// Normalizes and compares fields supported by both `russh-config` and OpenSSH.
///
/// Known intentional or tracked differences normalized here:
/// - `IdentityFile`: OpenSSH deduplicates identical paths; `russh-config` preserves duplicates.
/// - `ProxyCommand` vs `ProxyJump`: OpenSSH treats them as mutually exclusive (first wins) and
///   synthesizes a `proxycommand` from `ProxyJump`; `russh-config` stores each field independently.
/// - `StrictHostKeyChecking`: `russh-config` stores `Option<bool>` rather than OpenSSH's 4-state
///   enum, so comparison is restricted to explicit `yes`/`no` values.
fn compare_configs(
    russh: &Config,
    openssh: &OpenSshConfig,
    openssh_defaults: &OpenSshConfig,
) -> Vec<String> {
    let mut mismatches = Vec::new();

    if russh.host() != openssh.hostname {
        mismatches.push(format!(
            "hostname: russh={:?} vs openssh={:?}",
            russh.host(),
            openssh.hostname
        ));
    }

    if russh.user() != openssh.user {
        mismatches.push(format!(
            "user: russh={:?} vs openssh={:?}",
            russh.user(),
            openssh.user
        ));
    }

    if russh.port() != openssh.port {
        mismatches.push(format!(
            "port: russh={} vs openssh={}",
            russh.port(),
            openssh.port
        ));
    }

    let russh_dedup_identities = russh.host_config.identity_file.as_ref().map(|paths| {
        let mut seen = BTreeSet::new();
        paths
            .iter()
            .filter(|path| seen.insert((*path).clone()))
            .cloned()
            .collect::<Vec<_>>()
    });
    let openssh_explicit_identities: Option<Vec<PathBuf>> =
        if openssh.identity_files == openssh_defaults.identity_files {
            None
        } else {
            Some(openssh.identity_files.iter().map(PathBuf::from).collect())
        };
    if russh_dedup_identities != openssh_explicit_identities {
        mismatches.push(format!(
            "identity_file: russh={russh_dedup_identities:?} vs openssh={openssh_explicit_identities:?}"
        ));
    }

    let openssh_explicit_known_hosts: Option<PathBuf> =
        if openssh.user_known_hosts_file == openssh_defaults.user_known_hosts_file {
            None
        } else {
            Some(PathBuf::from(&openssh.user_known_hosts_file))
        };
    if russh.host_config.user_known_hosts_file != openssh_explicit_known_hosts {
        mismatches.push(format!(
            "user_known_hosts_file: russh={:?} vs openssh={openssh_explicit_known_hosts:?}",
            russh.host_config.user_known_hosts_file
        ));
    }

    let openssh_add_keys = match openssh.add_keys_to_agent.as_str() {
        "true" => AddKeysToAgent::Yes,
        "false" => AddKeysToAgent::No,
        "confirm" => AddKeysToAgent::Confirm,
        "ask" => AddKeysToAgent::Ask,
        other => {
            mismatches.push(format!("unexpected openssh addkeystoagent: {other:?}"));
            AddKeysToAgent::No
        }
    };
    let russh_add_keys = russh
        .host_config
        .add_keys_to_agent
        .unwrap_or(AddKeysToAgent::No);
    if russh_add_keys != openssh_add_keys {
        mismatches.push(format!(
            "add_keys_to_agent: russh={russh_add_keys:?} vs openssh={openssh_add_keys:?}"
        ));
    }

    if let Some(russh_strict) = russh.host_config.strict_host_key_checking {
        let expected = match openssh.strict_host_key_checking.as_str() {
            "false" => Some(false),
            "true" => Some(true),
            _ => None,
        };
        if let Some(expected) = expected
            && russh_strict != expected
        {
            mismatches.push(format!(
                "strict_host_key_checking: russh={russh_strict:?} vs openssh={:?}",
                openssh.strict_host_key_checking
            ));
        }
    }

    if russh.host_config.proxy_command.is_none()
        && russh.host_config.proxy_jump != openssh.proxy_jump
    {
        mismatches.push(format!(
            "proxy_jump: russh={:?} vs openssh={:?}",
            russh.host_config.proxy_jump, openssh.proxy_jump
        ));
    }

    if russh.host_config.proxy_jump.is_none()
        && openssh.proxy_jump.is_none()
        && russh.host_config.proxy_command != openssh.proxy_command
    {
        mismatches.push(format!(
            "proxy_command: russh={:?} vs openssh={:?}",
            russh.host_config.proxy_command, openssh.proxy_command
        ));
    }

    mismatches
}

fn arb_pattern_item() -> impl Strategy<Value = PatternItem> {
    (
        prop::bool::weighted(0.25),
        prop::sample::select(PATTERN_ATOMS),
    )
        .prop_map(|(negated, atom)| PatternItem {
            negated,
            atom: atom.to_string(),
        })
}

fn arb_directive() -> impl Strategy<Value = Directive> {
    prop_oneof![
        4 => prop::sample::select(HOSTNAMES).prop_map(|v| Directive::HostName(v.to_string())),
        4 => prop::sample::select(USERS).prop_map(|v| Directive::User(v.to_string())),
        4 => prop::sample::select(PORTS).prop_map(Directive::Port),
        3 => (
            prop::sample::select(IDENTITY_FILES),
            prop_oneof![Just(QuoteStyle::None), Just(QuoteStyle::Double)],
        )
            .prop_map(|(path, quote)| Directive::IdentityFile {
                path: path.to_string(),
                quote,
            }),
        2 => (
            prop::sample::select(KNOWN_HOSTS_FILES),
            prop_oneof![Just(QuoteStyle::None), Just(QuoteStyle::Double)],
        )
            .prop_map(|(path, quote)| Directive::UserKnownHostsFile {
                path: path.to_string(),
                quote,
            }),
        2 => prop_oneof![
            Just(AddKeysToAgent::Yes),
            Just(AddKeysToAgent::No),
            Just(AddKeysToAgent::Confirm),
            Just(AddKeysToAgent::Ask),
        ]
        .prop_map(Directive::AddKeysToAgent),
        2 => prop_oneof![
            Just(StrictHostKeyValue::Yes),
            Just(StrictHostKeyValue::No),
        ]
        .prop_map(Directive::StrictHostKeyChecking),
        1 => prop::sample::select(PROXY_COMMANDS)
            .prop_map(|v| Directive::ProxyCommand(v.to_string())),
        1 => prop::sample::select(PROXY_JUMPS).prop_map(|v| Directive::ProxyJump(v.to_string())),
    ]
}

fn arb_host_block() -> impl Strategy<Value = HostBlock> {
    (
        prop::collection::vec(arb_pattern_item(), 1..=3),
        prop::collection::vec(arb_directive(), 1..=5),
    )
        .prop_map(|(patterns, directives)| HostBlock {
            patterns,
            directives,
        })
}

fn arb_config_and_alias() -> impl Strategy<Value = (ConfigAst, String)> {
    (
        prop::collection::vec(arb_host_block(), 1..=4),
        prop::sample::select(ALIASES),
    )
        .prop_map(|(blocks, alias)| (ConfigAst { blocks }, alias.to_string()))
}

#[test]
fn supported_host_blocks_match_openssh() {
    if !openssh_available() {
        eprintln!("skipping differential test: `ssh` not found on PATH");
        return;
    }

    let openssh_defaults = match run_ssh_g("", "web") {
        Ok(defaults) => defaults,
        Err(err) => panic!("failed to read OpenSSH baseline defaults: {err}"),
    };

    let config = ProptestConfig {
        cases: 64,
        source_file: Some(file!()),
        failure_persistence: Some(Box::new(FileFailurePersistence::Off)),
        ..ProptestConfig::default()
    };
    let mut runner = TestRunner::new(config);
    let result = runner.run(&arb_config_and_alias(), |(ast, alias)| {
        let rendered = ast.render();
        let openssh = run_ssh_g(&rendered, &alias).map_err(TestCaseError::fail)?;
        let russh = parse(&rendered, &alias).map_err(|err| {
            TestCaseError::fail(format!("russh parse failed: {err}\nconfig:\n{rendered}"))
        })?;

        let mut temp_file =
            NamedTempFile::new().map_err(|err| TestCaseError::fail(err.to_string()))?;
        temp_file
            .write_all(rendered.as_bytes())
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
        let russh_from_path = parse_path(temp_file.path(), &alias)
            .map_err(|err| TestCaseError::fail(format!("parse_path failed: {err}")))?;
        prop_assert_eq!(russh.host(), russh_from_path.host());
        prop_assert_eq!(russh.user(), russh_from_path.user());
        prop_assert_eq!(russh.port(), russh_from_path.port());

        let mismatches = compare_configs(&russh, &openssh, &openssh_defaults);
        prop_assert!(
            mismatches.is_empty(),
            "alias={alias:?}\nmismatches:\n  {}\nconfig:\n{rendered}",
            mismatches.join("\n  ")
        );
        Ok(())
    });

    if let Err(err) = result {
        panic!("differential check against OpenSSH failed:\n{err}");
    }
}
