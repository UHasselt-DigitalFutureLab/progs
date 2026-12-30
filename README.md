# PRoGS: Progressive Rendering of Gaussian Splats

Brent Zoomers, Maarten Wijnants, Ivan Molenaers, Joni Vanherck, Jeroen Put, Lode Jorissen, Nick Michiels

**WACV 2025** | [Paper](https://openaccess.thecvf.com/content/WACV2025/html/Zoomers_PRoGS_Progressive_Rendering_of_Gaussian_Splats_WACV_2025_paper.html) | [arXiv](https://arxiv.org/abs/2409.01761) | [Project page](https://brent-zoomers.github.io/progs/) | [Web viewer](https://brent-zoomers.github.io/progs/#tool)

![Truck scene with the first 0.2%, 0.5%, 1% and 10% of its Gaussians](assets/teaser.jpg)

PRoGS sorts the Gaussians of a trained 3D Gaussian Splatting (3DGS) scene by their contribution to the training
views. A viewer that loads them in this order shows a good approximation of the scene early in the download.
Above: the first Gaussians in the order of the [antimatter15](https://github.com/antimatter15/splat) viewer and of PRoGS.

Our [web viewer](https://brent-zoomers.github.io/progs/#tool) opens any 3DGS `.ply`, sorts it, and shows it loading at
different network speeds.

## Installation

Requires an NVIDIA GPU and [conda](https://docs.conda.io).

```bash
git clone https://github.com/UHasselt-DigitalFutureLab/progs.git
cd progs
conda env create -f environment.yml
conda activate progs
```

## Usage

```bash
python src/progs.py output/truck                        # contribution (Sec. 3.1)
python src/progs.py output/truck --octree               # with octree (Sec. 3.2)
python src/progs.py output/truck --frustum 000001.jpg   # with view frustum (Sec. 3.3)
```

The input is an output folder of [3DGS](https://github.com/graphdeco-inria/gaussian-splatting), or a folder with a
`.ply` file and its `cameras.json`. The sorted scene is saved there as `progs.ply`. For models trained with `--eval`,
only the training views are used (this needs `cfg_args` in the folder).

- `--frustum`: view to start from, a name in `cameras.json`
- `--depth`: octree depth (default: 3)
- `--k`: contributions counted per pixel (default: 20, at most 32, 0 for all)
- `--width`: width of the training images (default: from `cameras.json`, at most 1600). Set it for smaller images, such as `images_4`.
- `--output`: output file

## Citation

```bibtex
@InProceedings{Zoomers_2025_WACV,
    author    = {Zoomers, Brent and Wijnants, Maarten and Molenaers, Ivan and Vanherck, Joni and Put, Jeroen and Jorissen, Lode and Michiels, Nick},
    title     = {PRoGS: Progressive Rendering of Gaussian Splats},
    booktitle = {Proceedings of the Winter Conference on Applications of Computer Vision (WACV)},
    month     = {February},
    year      = {2025},
    pages     = {3118-3127}
}
```

## License

Adapted from [3DGS](https://github.com/graphdeco-inria/gaussian-splatting) by Inria and MPII, and under the same license:
non-commercial research and evaluation only, see [LICENSE.md](LICENSE.md).
