# Jittor StarVLA development

- Keep StarVLA-specific integration in `jittor_starvla/`. Preserve public upstream APIs. Keep imports inert, version checks fail-closed and installed hooks reversible.
- Work from the latest target main on a `task/<slug>` branch. Submit a pull request to main. Preserve uncommitted changes. Stage only reviewed files. Do not force-push.
- `compatibility.json` identifies the admitted source revisions. A package version alone is insufficient. Re-run affected workloads after changing a revision, adapter, environment, case or tolerance.
- Treat `upstream/starVLA/` as immutable test and documentation snapshots. Run against a distinct pinned source checkout. Keep its original notices and verify `upstream/lock.json`.
- Keep scoped numerical workarounds isolated. Shared operator correctness belongs in Jittor, shared torch semantics in compat. Record upstream dependencies and retest after integration.
- Keep the English and Chinese documentation in sync. Edit support metadata and run `python tools/support_matrix.py --update` instead of editing generated pages.
- Run the host, source inventory, matrix and package checks in docs/testing.md before opening a PR. Report device, executed cases, skips, errors and fallback evidence separately. Never infer GPU acceptance from a host test.
- Do not commit credentials, private paths, raw logs, tensor dumps, weights, simulator assets or generated environments. Keep large files outside Git.
