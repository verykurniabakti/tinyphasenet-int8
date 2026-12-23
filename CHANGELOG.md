# Changelog

## 1.0.4 (23 Dec 2026)

- **Corrected the ORCID iD of one author in `CITATION.cff`.** The previous value belonged to another person with the same name. The code and the results are unchanged.

## 1.0.3 (23 Dec 2026)

- **Repository renamed** to `tinyphasenet-int8` (GitHub redirects the old address). `repository-code` in `CITATION.cff` now points to the new address.
- Script docstrings and firmware comments were neutralized and translated to English (commit `2b5a379`, made after v1.0.2). The code and the results are unchanged.

## 1.0.2 (4 Dec 2026)

- **English throughout.** Comments, docstrings, console messages and the comments written into generated firmware headers are in English. Field names of the result files (`results/**/*.json`) and the matching code are in English;
  the scripts that write them and the scripts that read them were changed together and the regenerated files were compared with the renamed shipped files (identical).
  Renamed fields (old to new): `rerata` to `mean`, `lama` to `reference`, `baru` to `replacement`, `cepat` to `fast`, `hasil` to `results`, `catatan` to `note`, `instruksi` to `instructions`,
  `instruksi_per_mac` to `instructions_per_mac`, `badan` to `body`, `maquina` to `machine`, `n_jendela` to `n_windows`, `n_pemanasan` to `n_warmup`, `n_ulang` to `n_repeats`, `sumber` to `source`,
  `latensi_ms` to `latency_ms`, `energi_mj` to `energy_mj`, `daya_mw` to `power_mw`, `muat_ram` to `fits_ram`, `konv` to `conv`, `standar` to `standard` (values and key suffixes), `asumsi` to `assumed`,
  `prediksi` to `prediction`, `kalibrasi` to `calibration`, `terkalibrasi` to `calibrated`, `beban` to `workload`, `laju_ns` to `rate_ns`, `uji_mundur_*` to `backtest_*`, `simulasi_*` to `simulation_*`,
  `galat_*` to `error_*`, `ukur_ms`/`ukur_mj` to `measured_ms`/`measured_mj`, `terukur` to `measured`, `titik` to `points`, `ringkasan` to `summary`, `loco` to `leave_one_out`, `nama` to `name`,
  `bytes_packed_teoretis` to `bytes_packed_theoretical`, `kualitas` to `quality`, `keputusan` to `decisions`, `lokasi` to `location`, `tipe` to `type`, `masuk`/`keluar` to `input`/`output`, `por_operator` to `per_operator`, `operasi_lain` to `other_operations`,
  `razao_standar_*` to `ratio_standard_*`, `rasio` to `ratio`, `resmi` to `official`, and the labels `Satu kanal`/`Tiga kanal` to `Single-channel`/`Three-channel`.
- Script option `--batas` (197_, 199_) is now `--limit`; temporary and cache names in English (`picking_formats_*`, `ptq_standard_test`, `_curves_ptq_standard`).
- The firmware serial labels are unchanged (they are part of the raw logs); documented in the README.
- New: `docs/USAGE.md` (user guide), `docs/TUTORIAL.md` (how-to recipes), this changelog.
- Fixed: the output name of the host kernel test (`firmware/host_kernel_test/run.sh`).

## 1.0.1 (3 Dec 2026)

- Folders, scripts and result files renamed to English.

## 1.0.0 (2 Dec 2026)

- First release: code, trained models, ESP32-S3 firmware, raw device logs, result files and scripts.
