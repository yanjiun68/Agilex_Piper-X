"""Pure vector and quaternion helpers used by HRIC task planning."""
import math


def rotate_vector_by_quaternion(vector, quaternion):
    """Rotate an XYZ vector by an XYZW quaternion."""
    x, y, z, w = quaternion
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx)]


def quaternion_multiply(left, right):
    """Hamilton product for quaternions represented as [x, y, z, w]."""
    x1, y1, z1, w1 = left
    x2, y2, z2, w2 = right
    return [w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2]


def rotation_between_vectors(source, destination):
    """Return the shortest-arc quaternion rotating source onto destination."""
    a = [float(v) for v in source]
    b = [float(v) for v in destination]
    an = math.sqrt(sum(v*v for v in a))
    bn = math.sqrt(sum(v*v for v in b))
    if an < 1e-9 or bn < 1e-9:
        raise RuntimeError('cannot aim using a zero-length direction')
    a = [v/an for v in a]
    b = [v/bn for v in b]
    dot = max(-1.0, min(1.0, sum(a[i]*b[i] for i in range(3))))
    if dot < -0.999999:
        # Antiparallel vectors have infinitely many 180-degree axes; pick an orthogonal helper.
        helper = [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0]
        axis = [a[1]*helper[2]-a[2]*helper[1],
                a[2]*helper[0]-a[0]*helper[2],
                a[0]*helper[1]-a[1]*helper[0]]
        norm = math.sqrt(sum(v*v for v in axis))
        return [v/norm for v in axis] + [0.0]
    cross = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
             a[0]*b[1]-a[1]*b[0]]
    quaternion = cross + [1.0 + dot]
    norm = math.sqrt(sum(v*v for v in quaternion))
    return [v/norm for v in quaternion]
