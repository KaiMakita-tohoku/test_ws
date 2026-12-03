#!/usr/bin/env python3
"""Display the original zentai3 URDF in Genesis without advancing physics."""
import argparse
import os
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--headless', action='store_true', help='Build and validate without a window')
    args = parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/zentai3-matplotlib')
    os.environ.setdefault('XDG_CACHE_HOME', '/tmp/zentai3-cache')
    import genesis as gs

    if args.backend == 'gpu':
        import torch
        if not torch.cuda.is_available():
            parser.error(
                'CUDA GPU is unavailable. Run nvidia-smi in your normal terminal; '
                'this process needs access to /dev/nvidia*. '
                'Try running this command outside the restricted execution environment.'
            )
        print(f'CUDA GPU: {torch.cuda.get_device_name(0)}', flush=True)

    package = Path(__file__).resolve().parents[1]
    tree = ET.parse(package / 'urdf/zentai3.urdf')
    # Resolve ROS package URIs explicitly so no ROS installation is required.
    for mesh in tree.iter('mesh'):
        uri = mesh.attrib['filename']
        prefix = 'package://zentai3/'
        path = package / uri[len(prefix):] if uri.startswith(prefix) else package / 'urdf' / uri
        if not path.is_file():
            raise FileNotFoundError(path)
        mesh.set('filename', str(path.resolve()))

    gs.init(backend=gs.cpu if args.backend == 'cpu' else gs.cuda)
    with tempfile.TemporaryDirectory(prefix='zentai3-genesis-') as tmp:
        urdf = Path(tmp) / 'zentai3.urdf'
        tree.write(urdf, encoding='utf-8', xml_declaration=True)
        scene = gs.Scene(
            show_viewer=not args.headless,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.2, -2.2, 1.7),
                camera_lookat=(0.0, 0.0, 0.65),
                camera_fov=40,
                refresh_rate=60,
            ),
        )
        robot = scene.add_entity(gs.morphs.URDF(
            file=str(urdf), fixed=True, collision=False,
            merge_fixed_links=False, prioritize_urdf_material=True,
        ))
        scene.build()
        print(f'zentai3 loaded: {robot.n_links} links, {robot.n_dofs} DOFs', flush=True)
        if not args.headless:
            try:
                while scene.viewer.is_alive():
                    scene.viewer.update()
                    time.sleep(1 / 60)
            except KeyboardInterrupt:
                pass


if __name__ == '__main__':
    main()
