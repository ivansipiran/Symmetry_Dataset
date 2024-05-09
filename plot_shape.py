#!/usr/bin/env python3
import argparse
import os
import polyscope as ps
import numpy as np
from symmetries import *
import lzma

parser = argparse.ArgumentParser()
#parser.add_argument('--path', type=str, default='', help='Path of dataset')
parser.add_argument('--file', type=str, default=1, help='Number of shape to plot')
#Add boolean argument
parser.add_argument("--no_sym", action='store_true', help='Use this option if you only want to plot the shape without symmetries')


opt = parser.parse_args()

sym = opt.file.split('.')[0] + '-sym.txt'

print(opt.file)
print(sym)

#Read points
#points = np.load(os.path.join(opt.path, 'points'+str(opt.id)+'.npz'))['points']
#with lzma.open(os.path.join(opt.path, opt.file), 'rb') as fhandle:
#    points = np.loadtxt(fhandle)
with lzma.open(opt.file, 'rb') as fhandle:
    points = np.loadtxt(fhandle)


print(points.shape)

if not opt.no_sym:
    symmetry_list = []
    #Read symmetries
    #with open(os.path.join(opt.path, sym)) as f:
    with open(sym) as f:
        num_symmetries = int(f.readline().strip())
        print(num_symmetries)
    
        for i in range(num_symmetries):
            L = f.readline().strip().split()
            if L[0]=="plane":
                L = L[1:]
                L = [float(x) for x in L]
                symmetry_list.append(SymmetryPlane(point=np.array(L[3:6]), normal=np.array(L[0:3])))
            elif L[0]=="axis":
                L = L[1:]
                L = [float(x) for x in L]
                symmetry_list.append(SymmetryAxis(point=np.array(L[3:6]), normal=np.array(L[0:3]), angle=float(L[6])))
            


ps.init()

ps.register_point_cloud("PC", points)
auxPoints = np.concatenate((points.T, np.ones((1,points.shape[0]))), axis=0)

if not opt.no_sym:
    for i, sym in enumerate(symmetry_list):
        if isinstance(sym, SymmetryPlane):
            mesh = ps.register_surface_mesh("sym_plane_"+str(i), sym.coords, sym.trianglesBase)
            mesh.set_transparency(0.8)
        elif isinstance(sym, SymmetryAxis):
            name = "sym_axis_"+str(i)
            ps.register_curve_network(name, np.array([-0.8*sym.normal+sym.point,0.8*sym.normal+sym.point]), np.array([[0,1]]), radius=0.01)

            if sym.angle == np.inf:
                continue
            print('Angle: ', np.degrees(sym.angle))
            rotPoints = rotationAxis(sym.angle, sym.point, sym.normal)@auxPoints
            #ps.register_point_cloud("Rot_PC_"+str(i), rotPoints[:3,:].T)
            
        
ps.show()