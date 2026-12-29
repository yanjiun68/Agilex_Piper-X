"""Build both MJCF scenes from the workspace PiPER training robot."""
from pathlib import Path
import xml.etree.ElementTree as ET
from math import pi, sin, cos
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REF = Path('../../../GPSR/mujoco_sim/worlds')
add = ET.SubElement


def vec(values):
    return ' '.join(f'{v:.8g}' for v in values)


def box(parent, center, half, color, **kw):
    return add(parent, 'geom', type='box', pos=vec(center), size=vec(half),
               rgba=color, **kw)


def scene(name):
    root = ET.parse(HERE / REF / 'piper_pick_place_training.xml').getroot()
    root.set('model', name)
    root.find('compiler').set('inertiagrouprange','2 3')
    assets = root.find('asset')
    assets.remove(assets.find('model'))
    for mesh in assets.findall('mesh'):
        mesh.set('file', str(REF / mesh.get('file')))
    world = root.find('worldbody')
    arm = world.find("body[@name='piper/arm_base_link']")
    world.clear()
    world.append(arm)
    arm.set('pos', '0 0 .75')
    root.find('option').attrib.update(integrator='Euler', timestep='.0005', cone='elliptic',
                                      solver='CG', iterations='15', impratio='5')
    add(root, 'statistic', center='.28 .04 .84', extent='1.55')
    add(root.find('visual'), 'headlight', ambient='.4 .4 .4', diffuse='.45 .45 .45')
    add(root.find('visual'), 'map', znear='.003')
    add(world, 'light', pos='.45 -.45 2.2', dir='0 .3 -1', diffuse='.7 .67 .6')
    add(world, 'camera', name='overview', pos='1.48 -.56 1.92',
        xyaxes='.45 .89 0 -.56 .28 .78', fovy='42')
    add(world, 'camera', name='overhead', pos='.28 0 2', xyaxes='0 1 0 -1 0 0')
    add(world, 'geom', type='plane', size='3 3 .1', rgba='.26 .29 .32 1')
    table = add(world, 'body', name='workbench')
    box(table, (.28, 0, .73), (.46, .57, .02), '.75 .58 .4 1', name='tabletop')
    for x in (-.12, .68):
        for y in (-.51, .51):
            box(table, (x, y, .355), (.027, .027, .355), '.16 .19 .2 1')
    for x in (-.058, .058):
        for y in (-.058, .058):
            add(table, 'geom', type='cylinder', pos=vec([x,y,.753]),
                size='.005 .003', rgba='.22 .23 .24 1')
    return root, world, assets


def laundry(world, assets):
    basket = add(world, 'body', name='laundry_basket', pos='.305 .35 .75')
    ivory = '.88 .89 .84 1'
    teal = '.06 .35 .36 1'
    box(basket, (0,0,.005), (.216,.179,.005), ivory)
    for i, length, offset in [(0,.216,.175), (1,.175,.212)]:
        for sign in (-1,1):
            def slat(u, z, width, height, color=ivory):
                xy = [u, sign*offset]
                size = [width, .004]
                box(basket, (*xy[::1-2*i], z), (*size[::1-2*i], height), color)
            for z in (.02,.046,.072,.098):
                slat(0,z,length,.006)
            for u in np.linspace(-length+.005, length-.005, 17):
                slat(u,.055,.004,.05)
            for s in (-1,1):
                slat(s*(length+.048)/2,.116,(length-.048)/2,.013)
            slat(0,.135,length,.007,teal)

    # Two oriented panels. Bridge only the shoulder, underarm and side edges.
    points, triangles, edges, index = [], [], {}, {}
    def vertex(x,y):
        if (x,y) not in index:
            index[x,y] = len(points)
            u = x*.019*(1-.065*sin(pi*y/16))
            v = (y-8)*.019 - max(abs(x)-4,0)**1.4*.0026
            if abs(x) == 2 and y == 14:
                u *= .77
                v += .009
            if abs(x) == 2 and y == 16:
                u *= 1.19
            # Mild residual wrinkles along the knit.
            z = .003*sin(70*u+10*v)*cos(28*v)+.002*sin(39*v-20*u)
            points.append((u,v,z))
        return index[x,y]

    for y in range(16):
        width = 10 if y >= 11 else 6
        for x in range(-width,width):
            if y >= 14 and -2 <= x < 2:
                continue
            a,b,c,d = [vertex(x+i,y+j) for i,j in ((0,0),(1,0),(1,1),(0,1))]
            triangles.extend([(a,b,c),(a,c,d)] if (x+y)%2 else [(a,b,d),(b,c,d)])
            for p,q in ((a,b),(b,c),(c,d),(d,a)):
                if (q,p) in edges:
                    del edges[q,p]
                else:
                    edges[p,q] = (x,y)
    n = len(points)
    points += [(x,y,z-.009) for x,y,z in points]
    triangles += [(c+n,b+n,a+n) for a,b,c in triangles]
    uv = np.array([(x/.42+.5, .5-y/.34) for x,y,z in points])
    coords = list(index)
    for p,q in edges:
        x,y = np.mean([coords[p],coords[q]],axis=0)
        if y == 0 or abs(x) == 10 or (abs(x)<=2 and y>=14):
            continue
        triangles.extend([(q,p,p+n),(q,p+n,q+n)])
    y,x = np.mgrid[:768,:960]
    weave = 7*np.sin(x*2+np.sin(y*1.5))+np.random.default_rng(3).normal(0,5,x.shape)
    fabric = np.full((*x.shape,3), [29,105,157])
    fabric[(abs(x-480)>363) | (y>690) | (np.hypot(x-480,y-35)<126)] = [19,54,98]
    fabric[(abs(y-287)<8) | (abs(y-315)<3)] = [225,236,228]
    fabric[(abs(y-301)<4)] = [240,155,51]
    Image.fromarray(np.clip(fabric+weave[:,:,None],0,255).astype('uint8')).save(HERE/'jersey.png')
    add(assets,'texture',name='jersey',type='2d',file='jersey.png')
    add(assets,'material',name='cotton',texture='jersey',specular='.04')
    flex = add(world,'flexcomp', name='tshirt', type='direct', dim='2',
               pos='.305 .35 .781', radius='.0025', mass='.045',
               point=vec(np.ravel(points)), element=vec(np.ravel(triangles)),
               material='cotton', texcoord=vec(uv.ravel()), flatskin='false')
    add(flex,'contact', selfcollide='bvh', friction='.85 .003 .0001',
        solref='.004 1', solimp='.95 .99 .001')
    add(flex,'elasticity', elastic2d='both', young='60000', poisson='.3',
        thickness='.00085', damping='.00025')
    add(world,'camera',name='basket', pos='.305 .35 1.39',xyaxes='1 0 0 0 1 0',fovy='42')


def build(name, populate):
    root, world, assets = scene(name)
    populate(world, assets)
    if populate is breakfast:
        root.find('option').attrib.update(solver='CG', iterations='40', integrator='implicitfast')
    ET.indent(root)
    ET.ElementTree(root).write(HERE / (name+'.xml'),encoding='utf-8')


def cereal_mesh(assets, rng, variant):
    # Rounded, puffed cross-section with two ears and an uneven baked surface.
    name = f'koko_{variant}'
    vertices, faces = [], []
    count = 36
    for j in range(9):
        lat = (j-4)*pi/9
        for i in range(count):
            a = 2*pi*i/count
            ear = sum(np.exp(22*(cos(a-t)-1)) for t in (.76,pi-.76))
            r = (.0062+.0026*ear)*cos(lat)**.58 * rng.uniform(.95,1.05)
            x,y = r*cos(a),r*sin(a)
            vertices.append((x, y, .0032*sin(lat)+26*x*x+rng.uniform(-.00024,.00024)))
            if j:
                p = i+j*count
                q = (i+1)%count+j*count
                faces.extend([(p-count,q-count,q),(p-count,q,p)])
    for i in range(1,count-1):
        faces.extend([(0,i+1,i),(288,288+i,289+i)])
    add(assets,'mesh', name=name, vertex=vec(np.ravel(vertices)),
        face=vec(np.ravel(faces)), scale=vec(rng.uniform(.94,1.06,3)))
    return name


def breakfast(world, assets):
    rng = np.random.default_rng(42)
    carton = add(world,'body',name='object_2025_cereal',pos='.34 -.14 .751')
    add(carton,'freejoint',name='object_2025_cereal/free')
    cocoa = '.30 .12 .055 1'
    def panel(pos, size, mass, **kw):
        box(carton,pos,size,cocoa,group='2',mass=str(mass),friction='.74 .002 .0001',
            solref='.003 1', **kw)
    panel((0,0,.001),(.07,.025,.001),.004)
    for s in (-1,1):
        panel((s*.069,0,.09),(.001,.023,.088),.004)
        panel((0,s*.024,.09),(.07,.001,.088),.01)
        panel((0,s*.034,.189),(.069,.0007,.0145),.001,euler=vec([-s*.68,0,0]))
    # UV-mapped print on both broad faces. Only the panels carry contact.
    from carton_print import print_carton
    print_carton(HERE/'carton.png')
    add(assets,'texture',type='2d',name='print',file='carton.png')
    add(assets,'material',name='card',texture='print',specular='.12')
    add(assets,'mesh',name='label',inertia='shell',
        vertex='-.07 0 0 .07 0 0 .07 0 .178 -.07 0 .178',
        face='0 1 2 0 2 3',texcoord='0 1 1 1 1 0 0 0')
    for s in (-1,1):
        add(carton,'geom',type='mesh',mesh='label',material='card',
            pos=vec([0,s*.0251,0]),euler=vec([0,0,pi if s>0 else 0]),
            group='1',mass='0',contype='0',conaffinity='0')
    meshes = [cereal_mesh(assets,rng,k) for k in range(6)]
    for k in range(180):
        layer, cell = divmod(k,14)
        x = (cell%7-3)*.0185 + rng.uniform(-.0006,.0006)
        y = (cell//7-.5)*.020 + rng.uniform(-.001,.001)
        piece = add(world,'body',name=f'cereal_{k:03}',pos=vec([.34+x,-.14+y,.759+layer*.012]),
                    euler=vec([*rng.uniform(-.18,.18,2),rng.uniform(-pi,pi)]))
        add(piece,'freejoint')
        shade = rng.uniform(.72,1.22)
        add(piece,'geom',type='mesh',mesh=rng.choice(meshes),mass='.00017',group='2',
            rgba=vec([.42*shade,.205*shade,.092*shade,1]),condim='6', priority='1',
            friction='.48 .0003 .00012',solref='.003 1',solimp='.95 .99 .001')

    bowl = add(world,'body',name='breakfast_bowl',pos='.36 .14 .751')
    add(bowl,'freejoint')
    glaze = '.25 .62 .67 1'
    add(bowl,'geom',type='cylinder',size='.052 .004',pos='0 0 .004',
        mass='.115',group='2',rgba=glaze)
    for i in range(40):
        a = i*pi/20
        wall = add(bowl,'body',euler=vec([0,0,a]))
        box(wall,(.068,0,.035),(.003,.007,.037),glaze,
            euler='0 .52 0',group='2',mass='.005')
        add(wall,'geom',type='capsule',fromto='.086 -.007 .067 .086 .007 .067',
            size='.0035',rgba='.92 .95 .97 1',group='2',mass='.0005')
    add(world,'camera',name='carton',pos='.34 -.54 1.12',xyaxes='1 0 0 0 .55 .84',fovy='33')
    add(world,'camera',name='contents',pos='.34 -.14 1.09',xyaxes='1 0 0 0 1 0',fovy='44')


if __name__ == '__main__':
    build('doing_laundry_mujoco', laundry)
    build('serving_breakfast_mujoco', breakfast)
