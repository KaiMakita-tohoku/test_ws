"""Analytic checks of STL volume/centroid/tensor integration, using system SciPy."""
import importlib.util
from pathlib import Path
import unittest
import tempfile
import csv
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

script=Path(__file__).resolve().parents[1]/'scripts/update_material_inertias.py'
spec=importlib.util.spec_from_file_location('material_inertias',script)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class MaterialInertias(unittest.TestCase):
    def test_csv_inputs_and_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'inputs.csv'
            fields = ['link_name', 'material', 'mass_kg', 'density_kg_m3']
            def write(rows):
                with path.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.writer(stream); writer.writerow(fields); writer.writerows(rows)
            write([['a', 'S45C', '', '7850'], ['b', '', '0.49', ''], ['c', '', '', '']])
            settings = module.csv_settings(path)
            self.assertEqual(settings['materials']['a']['density_kg_m3'], 7850)
            self.assertEqual(settings['inputs']['b']['mass_kg'], .49)
            self.assertEqual(settings['skipped'], ['c'])
            write([['a', '', '0.49', '600']])
            with self.assertRaisesRegex(ValueError, 'Both mass and density'):
                module.csv_settings(path)
            self.assertEqual(module.csv_settings(path, True)['inputs']['a']['mass_kg'], .49)
            for bad in ('-1', '0', 'nan', 'inf'):
                write([['a', '', bad, '']])
                with self.assertRaises(ValueError): module.csv_settings(path)
            write([['a', '', '1', ''], ['a', '', '2', '']])
            with self.assertRaisesRegex(ValueError, 'duplicate'): module.csv_settings(path)

    def test_specified_mass_scales_tensor_in_link_frame(self):
        # Unit tetrahedron: V=1/6, COM=(1/4,1/4,1/4).
        vertices = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=float)
        triangles = vertices[[[0,2,1],[0,1,3],[0,3,2],[1,2,3]]]
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            (package/'meshes').mkdir(); (package/'urdf').mkdir()
            record = np.dtype([('normal','<f4',3),('vertices','<f4',(3,3)),('attribute','<u2')])
            data = np.zeros(4, dtype=record); data['vertices'] = triangles
            (package/'meshes/box.STL').write_bytes(bytes(80)+(4).to_bytes(4,'little')+data.tobytes())
            urdf = package/'urdf/test.urdf'
            urdf.write_text('''<robot name="test"><link name="a"><inertial>
              <origin xyz="0 0 0" rpy="0 0 0"/><mass value="99"/>
              <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
              </inertial><visual><origin xyz="1 2 3" rpy="0 0 0"/>
              <geometry><mesh filename="package://test/meshes/box.STL"/></geometry>
              </visual></link></robot>''')
            settings = {'links': {'a':'a'}, 'materials': {'a':{'density_kg_m3':1}},
                        'inputs': {'a':{'mass_kg':2, 'density_kg_m3':None}}}
            before = urdf.read_bytes()
            report = module.update(urdf, settings)[0]
            self.assertEqual(urdf.read_bytes(), before)
            self.assertEqual(report['mass_kg'], 2)
            self.assertAlmostEqual(report['density_kg_m3'], 12)
            np.testing.assert_allclose(report['center_of_mass_m'], [1.25,2.25,3.25])
            expected = np.full((3,3), .025); np.fill_diagonal(expected, .15)
            np.testing.assert_allclose(report['inertia_kg_m2'], expected)
            module.update(urdf, settings, write=True)
            inertial = ET.parse(urdf).find('link/inertial')
            self.assertEqual(float(inertial.find('mass').get('value')), 2)
            self.assertEqual(inertial.find('origin').get('rpy'), '0 0 0')
            # An open surface must fail by default; the explicitly requested
            # convex hull recovers the tetrahedron and the same physical tensor.
            (package/'meshes/box.STL').write_bytes(bytes(80)+(3).to_bytes(4,'little')+data[:3].tobytes())
            with self.assertRaisesRegex(ValueError, 'Open STL'):
                module.update(urdf, settings)
            settings['convex_hull_links'] = ['a']
            approximate = module.update(urdf, settings)[0]
            self.assertIsNotNone(approximate['approximation'])
            np.testing.assert_allclose(approximate['inertia_kg_m2'], expected)
            np.testing.assert_allclose(approximate['center_of_mass_m'], [1.25,2.25,3.25])

    def test_box_density_centroid_tensor_and_winding(self):
        vertices=np.array([[-1,-2,-3],[1,-2,-3],[1,2,-3],[-1,2,-3],
                           [-1,-2,3],[1,-2,3],[1,2,3],[-1,2,3]],dtype=float)
        faces=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                        [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
        triangles=vertices[faces];density=2700.;expected_mass=48*density
        expected_tensor=np.diag([expected_mass*(4**2+6**2)/12,
                                 expected_mass*(2**2+6**2)/12,
                                 expected_mass*(2**2+4**2)/12])
        rotation=Rotation.from_euler('xyz',[.3,-.5,.7]).as_matrix();offset=np.array([120.,-31.,4.])
        for values,center,tensor in ((triangles,np.zeros(3),expected_tensor),
            (triangles[:,::-1],np.zeros(3),expected_tensor),
            (triangles@rotation.T+offset,offset,rotation@expected_tensor@rotation.T)):
            mass,com,inertia,_=module.mass_properties(values,density)
            self.assertAlmostEqual(mass,expected_mass,places=5)
            np.testing.assert_allclose(com,center,atol=1e-10)
            np.testing.assert_allclose(inertia,tensor,atol=1e-7)


if __name__=='__main__':unittest.main()
