{ pkgs ? import
    (fetchTarball {
      # nixup: pin=jpetrucciani/nix;
      name = "jpetrucciani-2026-12-01";
      url = "https://github.com/jpetrucciani/nix/archive/e593698619d35cf8470be272120db942c8d5376d.tar.gz";
      sha256 = "1k2prv4q056ydv9p3224fvimfp4js82pmd2hf1p7f0j2143fng1s";
    })
    { overlays = [ _rust ]; }
, _rust ? import
    (fetchTarball {
      name = "oxalica-2026-12-01";
      url = "https://github.com/oxalica/rust-overlay/archive/b444040d9bdb292abbd223922d24d57f7ee8b7cd.tar.gz";
      sha256 = "011mx5v6vgqgmvrkj1j5ba48nh445cl11p01vvp8lhgyw5lz3xa4";
    })
}:
let
  name = "quartz";
  target = "x86_64-unknown-linux-musl";
  rust = pkgs.rust-bin.selectLatestNightlyWith (toolchain: toolchain.default.override {
    extensions = [ "rust-src" "rustc-dev" "rust-analyzer" ];
    targets = [ target ];
  });
  rustPlatform = pkgs.makeRustPlatform {
    cargo = rust;
    rustc = rust;
  };
  rustSrc = pkgs.lib.fileset.toSource {
    root = ./.;
    fileset = pkgs.lib.fileset.unions [
      ./LICENSE
      ./rust/Cargo.toml
      ./rust/Cargo.lock
      ./rust/crates
    ];
  };
  muslCc = "${pkgs.pkgsStatic.stdenv.cc}/bin/${pkgs.pkgsStatic.stdenv.cc.targetPrefix}cc";
  qz-unwrapped = rustPlatform.buildRustPackage {
    pname = "qz-unwrapped";
    version = "0.1.2";
    src = rustSrc;
    sourceRoot = "source/rust";
    cargoLock.lockFile = ./rust/Cargo.lock;
    cargoBuildFlags = [ "-p" "qz-cli" "--target" target ];
    cargoTestFlags = [ "-p" "qz-cli" ];
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER = muslCc;
    CC_x86_64_unknown_linux_musl = muslCc;
    AR_x86_64_unknown_linux_musl = "${pkgs.pkgsStatic.stdenv.cc.bintools.bintools_bin}/bin/${pkgs.pkgsStatic.stdenv.cc.targetPrefix}ar";
    nativeBuildInputs = [ pkgs.installShellFiles ];
    installPhase = ''
      runHook preInstall
      install -Dm755 target/${target}/release/qz "$out/bin/qz"
      installShellCompletion --cmd qz \
        --bash <("$out/bin/qz" completions bash) \
        --fish <("$out/bin/qz" completions fish) \
        --zsh <("$out/bin/qz" completions zsh)
      runHook postInstall
    '';
    meta = {
      description = "Static pure-Rust multimodal CLI client for Quartz servers (unwrapped)";
      license = pkgs.lib.licenses.mit;
      mainProgram = "qz";
    };
  };
  qz = pkgs.symlinkJoin {
    name = "qz-${qz-unwrapped.version}";
    paths = [ qz-unwrapped ];
    nativeBuildInputs = [ pkgs.makeBinaryWrapper ];
    postBuild = ''
      wrapProgram $out/bin/qz \
        --prefix PATH : ${pkgs.lib.makeBinPath [ pkgs.ffmpeg-headless ]}
    '';
    meta = {
      description = "Static pure-Rust multimodal CLI client for Quartz servers (wrapped with ffmpeg-headless)";
      license = pkgs.lib.licenses.mit;
      mainProgram = "qz";
    };
  };
  uvEnv = pkgs.uv-nix.mkEnv {
    inherit name;
    python = pkgs.python313;
    workspaceRoot = pkgs.lib.fileset.toSource {
      root = ./.;
      fileset = pkgs.lib.fileset.unions [
        ./pyproject.toml
        ./uv.lock
      ];
    };
    gitignore = false;
    pyprojectOverrides = final: prev: { };
    enableCuda = true;
  };

  envVars = {
    NIXUP = "0.0.15";
  } // uvEnv.uvEnvVars;

  scripts = {
    build-qz-static = pkgs.writeShellScriptBin "build-qz-static" ''
      set -euo pipefail
      exec ${pkgs.cargo-zigbuild}/bin/cargo-zigbuild zigbuild \
        --manifest-path rust/Cargo.toml \
        --release \
        --target ${target} \
        -p qz-cli "$@"
    '';
  };

  tools = with pkgs; {
    cli = [
      jfmt
      nixup
    ];
    rust = [
      cargo-zigbuild
      rust
      pkg-config
      openssl
    ];
    uv = [ uv uvEnv ];
    scripts = pkgs.lib.attrsets.attrValues scripts;
  };

  paths = pkgs.lib.flatten [ (builtins.attrValues tools) ];
  env = pkgs.buildEnv {
    inherit name paths;
    buildInputs = paths;
  };
in
(env.overrideAttrs (old: {
  inherit name;
  env = (old.env or { }) // envVars;
})) // { inherit qz qz-unwrapped scripts; }
