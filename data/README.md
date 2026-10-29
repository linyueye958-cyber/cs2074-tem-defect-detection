# Local data placement

These files are intentionally kept outside Git:

```text
data/
├── DataSetFinal.zip  # public FeCrAl archive from https://doi.org/10.6084/m9.figshare.8266484
└── annotations.xml  # reviewed three-class CVAT for images 1.1 export
```

The XML used for the initial experiment was exported from a separate CVAT task so the collaborator's original task remained intact. Its active box labels are `open_loop`, `closed_loop`, and `black_dot`. The 427 regions adjudicated as outside these classes were removed from the XML. Keep a backup before editing or re-exporting it.

You can supply different paths with `--images-zip` and `--annotations-xml` to both `validate_data.py` and `train.py`.
