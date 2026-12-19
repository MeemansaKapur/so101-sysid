# Pinned upstream model

- Repository: https://github.com/google-deepmind/mujoco_menagerie
- Directory: `robotstudio_so101/`
- Commit: `c78175e250ba36b0c131b8886bdce64eb77bb22a` (fetched 2026-12-19)
- Upstream derivation: TheRobotStudio SO-ARM100 `so101_new_calib.xml`
  (commit aec17bbc256d1a7342d53aaa4950595d4c30b40d), see `CHANGELOG.md`.
- License: Apache-2.0 (`LICENSE.upstream`).

Files copied verbatim: `so101.xml`, `scene.xml`, `assets/*.stl`, `CHANGELOG.md`.
No upstream file is edited in place. Every change this project makes to the model
is applied programmatically in `src/sysid/model.py` (MjSpec / MjModel fields), so the
diff against upstream is always code-reviewable.
