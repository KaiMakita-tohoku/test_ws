"""python asset.py      assets/ee5.usda: the gripper of ee_trajectory_isaac (unchanged shapes, masses, fingers) with a pitch joint about the lateral axis through the TCP behind the yaw joint. The old asset is only read."""
import shutil

from pose import HERE


def build():
    import gripper as G
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    to = HERE / 'assets/ee5.usda'
    shutil.copy(G.USD, to)
    st = Usd.Stage.Open(str(to))
    b = UsdGeom.Xform.Define(st, '/ee/link_yaw').GetPrim()                  # like the other virtual links: 50 g, no shape
    UsdPhysics.RigidBodyAPI.Apply(b)
    m = UsdPhysics.MassAPI.Apply(b)
    m.CreateMassAttr(.05), m.CreateCenterOfMassAttr(Gf.Vec3f(0)), m.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-4)), m.CreatePrincipalAxesAttr(Gf.Quatf(1))
    st.RemovePrim('/ee/ee_base/tcp_yaw')
    for name, parent, child, axis in (('tcp_yaw', 'link_z', 'link_yaw', 'Z'), ('tcp_pitch', 'link_yaw', 'ee_base', 'Y')):
        j = UsdPhysics.RevoluteJoint.Define(st, f'/ee/{child}/{name}')
        j.CreateBody0Rel().SetTargets([f'/ee/{parent}']), j.CreateBody1Rel().SetTargets([f'/ee/{child}']), j.CreateAxisAttr(axis)
        for a in (j.CreateLocalRot0Attr, j.CreateLocalRot1Attr):
            a(Gf.Quatf(1))
        for a in (j.CreateLocalPos0Attr, j.CreateLocalPos1Attr):
            a(Gf.Vec3f(0))
        UsdPhysics.DriveAPI.Apply(j.GetPrim(), 'angular').CreateTypeAttr('force')
    st.GetRootLayer().Save()
    print('wrote', to)


if __name__ == '__main__':
    build()
