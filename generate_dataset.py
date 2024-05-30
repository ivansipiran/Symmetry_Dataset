#!/usr/bin/env python3
import numpy as np
import sys
import os
import argparse

from pathlib import Path
from tqdm import tqdm
from shapes import *
from transformations import *

from functools import partial

def split_dataset(ind_tr, split_perc, debug=False):
    # To split the dataset, we just take ind_tr, the current transform partition of the randomly permuted indices, and we split it
    train_perc, val_perc, test_perc = split_perc
    train_indices, val_indices, test_indices = np.split(ind_tr, [int(round(len(ind_tr)*train_perc)), int(round(len(ind_tr)*(train_perc+val_perc)))])
    if debug:
        print(f'{train_indices = } - {len(train_indices) = }')
        print(f'{val_indices = }   - {len(val_indices) = }')
        print(f'{test_indices = }  - {len(test_indices) = }')
    split_indices = (train_indices, val_indices, test_indices)
    return split_indices

def generate_and_save_shape(opt, shapes, ind_tr, i, type_shape, max_symmetries, split_indices, debug=False):
    shape = np.random.choice(shapes)

    if debug:
        pid = os.getpid()
        print(f'Spawning PID: {pid} for shape {ind_tr[i]} - idx {i} and type: {shape}')

    shape1, shape = generate_shape(opt, shape, ind_tr, i, type_shape)

    base_path = Path(opt.output_path)
    base_path.mkdir(exist_ok=True)

    train_indices, val_indices, test_indices = split_indices

    if ind_tr[i] in train_indices:
        split_str = 'train'
    elif ind_tr[i] in val_indices:
        split_str = 'valid'
    else:
        split_str = 'test'

    fn_out_path = base_path / split_str / shape
    fn_out_path.mkdir(exist_ok=True, parents=True)

    shape1.save_benchmark_shape(fn_out_path, str(ind_tr[i]).zfill(6) + '-' + shape + '-' + tr + '-', file_fmt=opt.output_fmt, number_fmt='%.5f')
    
    if len(shape1.symmetry_list) > max_symmetries:
        max_symmetries = len(shape1.symmetry_list)

    return shape1, shape, max_symmetries


def generate_shape(opt, shape, ind_tr, i, type_shape):
    #Choice shape type
    conic = True if np.random.rand() >= opt.conic_prob else False #Is it conic?

    #Generate the shape (curve parameters are hard-coded?)
    if shape=='citrus':
        b = np.random.randint(low=1, high=13)
        shape1 = citrus(a=1, b=b,conic=conic)
        type_shape['citrus'].append(ind_tr[i])
    elif shape=='m_convexities':
        a = 0.5 + 0.1*np.random.randint(0,6)
        b = 0.2 + 0.1*np.random.randint(0,7)
        num = np.random.randint(3,9)
        shape1 = m_convexities(a=a, b=b, N=120,num=num, conic=conic)
        type_shape['m_convexities'].append(ind_tr[i])
    elif shape=='geometric_petal':
        a = np.random.rand() + 1.0
        b = np.random.randint(1,6)
        num = np.random.randint(1,6)
        shape1 = geometric_petal_b(a=a, b=b, num=num, N=120, conic=conic)
        type_shape['geometric_petal'].append(ind_tr[i])
    elif shape=='lemniscate':
        shape1 = lemniscate_bernoulli(N = 120, conic=conic)
        type_shape['lemniscate'].append(ind_tr[i])
    elif shape=='egg_keplero':
        shape1 = egg_keplero(N=120, conic=conic)
        type_shape['egg_keplero'].append(ind_tr[i])
    elif shape=='mouth_curve':
        shape1 = mouth_curve(N=120, conic=conic)
        type_shape['mouth_curve'].append(ind_tr[i])
    elif shape=='astroid':
        shape1 = astroid(N = 120, conic=conic)
        type_shape['astroid'].append(ind_tr[i])
    elif shape=='revolution':
        shape1 = revolution_surface(N = 120)
        type_shape['revolution'].append(ind_tr[i])
    elif shape=='cylinder':
        b = 0.5 + np.random.rand()
        shape1 = cylinder(a=1.0, b=b, N = 120,conic=conic)
        type_shape['cylinder'].append(ind_tr[i])
    elif shape=='square':
        b = 0.5 + np.random.rand()
        shape1 = square(a=1.0, b=b, N = 120, conic=conic)
        type_shape['square'].append(ind_tr[i])
    
    #Once the shape is generated, we apply the transformations
    if tr == 'uniform' or tr == 'undersampling+uniform':
        nL = [15,17,19,20]
        numLevels = len(nL)
        n = np.random.randint(0,numLevels)
        T = 0.3 + 0.5*np.random.rand()
        T = round(T * shape1.points.shape[0])
        shape1.apply_uniform_noise(nL[n],T)
    
    if tr == 'gaussian' or tr=='undersampling+gaussian':
        nL = [20,23,27,30]
        numLevels = len(nL)
        n = np.random.randint(0,numLevels)
        T = 0.3 + 0.5*np.random.rand()
        T = round(T * shape1.points.shape[0])
        shape1.apply_uniform_noise(nL[n],T)
    
    if tr == 'undersampling' or tr=='undersampling+gaussian' or tr=='undersampling+uniform':
        T = 0.3 + 0.5*np.random.rand()
        T = round(T * shape1.points.shape[0])
        shape1.apply_undersampling(T)
    
    #Apply rigid transformation a 80% of the cases
    if np.random.rand() <= opt.rotation_prob:
        #R = random_rotation_matrix()
        R = random_rotation_matrix(rotate_x=opt.rotate_x, rotate_y=opt.rotate_y, rotate_z=opt.rotate_z)
        shape1.apply_rotation(R)
        
    if np.random.rand() <= opt.translation_prob:
        x = np.random.rand()
        y = np.random.rand()
        z = np.random.rand()

        shape1.apply_traslation(x, y, z)
    
    if opt.partiality_prob > 0.0:
        if np.random.rand() <= opt.partiality_prob:
            num_points = shape1.points.shape[0]
            index = np.random.randint(0,num_points)
            point = shape1.points[index]

            k = round(opt.partiality_rate * num_points)
            dist = np.linalg.norm(shape1.points - point, axis=1)
            index = np.argsort(dist)
            index = index[:k]

            #Remove points
            shape1.points = np.delete(shape1.points, index, axis=0)

    return shape1, shape


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_path', type=str, default='/tmp/symmetries-dataset', help='Path to store the dataset')
    parser.add_argument('--output_fmt',  type=str, default='xz', help='The format in which the shapes will be saved. Valid formats: txt (uncompressed), npz, gz, xz (best)')
    parser.add_argument('--N', type=int, default=100, help='Number of shapes in the dataset')
    parser.add_argument('--seed', type=int, default=13, help='Random seed for the generation')
    parser.add_argument('--conic_prob', type=float, default=0.5, help='Probability of occurrence of conic shapes')
    parser.add_argument('--rotation_prob', type=float, default=0.8, help='Probability of occurrence of rotation')
    parser.add_argument('--translation_prob', type=float, default=0.8, help='Probability of occurrence of translation')
    parser.add_argument('--partiality_prob',type=float, default=0.0 , help='Probability of occurrence of partiality')
    parser.add_argument('--partiality_rate',type=float, default=0.0 , help='Ratio of partiality to apply')
    parser.add_argument('--generate_gt_dir', action='store_true', default=False, help='generate separate _gt directory with ground truth information')
    parser.add_argument('--parallel', type=str, default='none', help='Parallelization mechanism for the shape generation loop. Possible values: [none, multiprocessing, multithreading]')
    parser.add_argument('--split', type=str, default='70/20/10', help='Split percentages (training/validation/testing) for this dataset')
    parser.add_argument('--debug', action='store_true', default=False, help='Print debug messages')
    parser.add_argument('--rotate_x', action='store_true', default=False, help='generate rotations on the x-axis with a probability of "rotation_prob"')
    parser.add_argument('--rotate_y', action='store_true', default=False, help='generate rotations on the y-axis with a probability of "rotation_prob"')
    parser.add_argument('--rotate_z', action='store_true', default=False, help='generate rotations on the z-axis with a probability of "rotation_prob"')

    opt = parser.parse_args()

    np.random.seed(opt.seed) #Initialize the random seed


    if opt.output_fmt not in ['txt', 'npz', 'gz', 'xz']:
        raise Exception("Invalid output format. Valid formats: txt (uncompressed), npz, gz, xz (best)")

    if opt.parallel == 'none':
        print(f'Running in single thread mode...')
    elif opt.parallel == 'multithreading':
        print(f'Running in multithreading mode...')
        from concurrent import futures
    elif opt.parallel == 'multiprocessing':
        print(f'Running in multiprocessing mode...')
        from concurrent import futures
    else:
        raise Exception("Invalid parallelization mechanism. Possible values: [none, multiprocessing, multithreading]")



    split_perc = [float(x)/100 for x in opt.split.split('/')]
    if opt.debug:
        print(f'{split_perc = }')

    #List of transformations
    transformations = ['clean','uniform','gaussian', 'undersampling', 'undersampling+uniform','undersampling+gaussian']
    #transformations = ['clean']

    #List of shapes
    #shapes = ['citrus', 'm_convexities', 'geometric_petal', 'lemniscate', 'egg_keplero', 'mouth_curve', 'astroid', 'square', 'cylinder']
    shapes = ['citrus', 'm_convexities', 'geometric_petal', 'lemniscate', 'egg_keplero', 'mouth_curve', 'astroid', 'square', 'cylinder', 'revolution']
    #shapes = ['m_convexities']
    #shapes = ['revolution']
    #shapes = ['square','cylinder']
    
    #Dictionary to store the indices of each type of shape
    type_shape = dict()

    #The dictionary is initialized with empty lists
    for x in shapes:
        type_shape[x] = []
    
    #Number of shapes per transformation. If the division is not exact, we generate more shapes than required
    N = round(opt.N/len(transformations)) #Number of shapes per transformation

    max_symmetries = 1

    #In order to generate random indices for each transformation, we generate a random permutation of the indices
    indices = np.random.permutation(N*len(transformations))

    #For each transformation
    for idxtr, tr in enumerate(tqdm(transformations)):
        #Take the indices for the current transformation
        ind_tr = indices[idxtr*N:(idxtr+1)*N]
        if opt.debug:
            print(f'{ind_tr = } - {len(ind_tr) = }')

        split_indices = split_dataset(ind_tr, split_perc, debug=opt.debug)

        if opt.parallel == 'none':
            for i in tqdm(range(N), leave=False):
                result = generate_and_save_shape(opt, shapes, ind_tr, i, type_shape, max_symmetries, split_indices, debug=opt.debug)
                if opt.debug:
                    print(f'{result = }')
                _, _, max_symmetries = result
        elif opt.parallel == 'multithreading':
            with futures.ThreadPoolExecutor (max_workers=os.cpu_count()*8) as pool:
                for i in tqdm(range(N), leave=False):
                    future = pool.submit(generate_and_save_shape, opt, shapes, ind_tr, i, type_shape, max_symmetries, split_indices, debug=opt.debug)
                    result = future.result()
                    if opt.debug:
                        print(f'{result = }')
                    _, _, max_symmetries = result
        elif opt.parallel == 'multiprocessing':
            with futures.ProcessPoolExecutor(max_workers=os.cpu_count()*8) as pool:
                for i in tqdm(range(N), leave=False):
                    future = pool.submit(generate_and_save_shape, opt, shapes, ind_tr, i, type_shape, max_symmetries, split_indices, debug=opt.debug)
                    result = future.result()
                    if opt.debug:
                        print(f'{result = }')
                    _, _, max_symmetries = result
   
        if opt.generate_gt_dir:
            #Save the groundtruth for transformations    
            gt_path = out_path / '_gt'
            gt_path.mkdir(exist_ok=True)

            save_path = gt_path / (tr +'.txt')
            np.savetxt(save_path, ind_tr, fmt='%d')
    
    if opt.generate_gt_dir:
        #Save the groundtruth for type of shape
        for k,v in type_shape.items():
            save_path=os.path.join(gt_path, k + '.txt')
            np.savetxt(save_path, np.asarray(v),fmt='%d')
    
    print(f'Max. number of symmetries: {max_symmetries}')


