# `quanttoolbox.viz`

## `viz.export`

<a id="save-a-figure"></a>

### Export a figure in several formats

`save_graphic` writes one file for each combination of format and resolution.
This example prints the two paths before the temporary directory closes.
To keep the files, pass `output_dir="figures"`. Choose a new name to avoid
overwriting an earlier export.

```python
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from quanttoolbox.viz.export import save_graphic

years = range(6)
fig, ax = plt.subplots()
ax.plot(years, [100 / 1.04**t for t in years], marker="o")
ax.set(xlabel="Years until payment", ylabel="Present value of 100 at 4%")
with TemporaryDirectory() as output_dir:
    paths = save_graphic(
        fig, "discounting", output_dir=output_dir,
        formats=("png", "pdf"), resolutions=(200,),
    )
    for path in paths:
        print(path.relative_to(output_dir))
plt.close(fig)
```

::: quanttoolbox.viz.export
