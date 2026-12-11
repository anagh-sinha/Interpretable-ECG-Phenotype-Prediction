# data/

Nothing in this folder is committed except this file (see `.gitignore`).

`data/echonext` should be a symbolic link to the EchoNext v1.1.1 download
(PhysioNet, credentialed access and a signed data-use agreement required):

```bash
ln -sfn /projectnb/ec500wc/projects/project_team_10/<user>/data/echonext data/echonext
```

Expected contents:

| File | What it is |
|---|---|
| `echonext_metadata_100k.csv` | one row per ECG: ids, split, echo values and labels, machine intervals |
| `EchoNext_{train,val,test}_waveforms.npy` | raw signals, shape `(n_ecgs, 1, 2500, 12)`: 10 s, 250 Hz, 12 leads |
| `derived/` | tables created by our scripts (labels, markers, PCA features) |

The derived tables are per patient and therefore also restricted: they stay on the cluster.
