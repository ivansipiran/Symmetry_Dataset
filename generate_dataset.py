#!/usr/bin/env python3
import numpy as np
import os
import argparse

from pathlib import Path
from tqdm import tqdm
from shapes import *
from transformations import *

from functools import partial

#def generate_and_save_shape(opt, ind_tr, i, shapes, type_shape, max_symmetries):
def generate_and_save_shape(opt, shapes, ind_tr, i, type_shape, max_symmetries):
    shape = np.random.choice(shapes)

    pid = os.getpid()
    print(f'Spawning PID: {pid} for shape {ind_tr[i]} - idx {i} and type: {shape}')

    shape1, shape = generate_shape(opt, shape, ind_tr, i, type_shape)

    out_path = Path(opt.output_path)
    out_path.mkdir(exist_ok=True)
    cls_path = out_path # / shape
    cls_path.mkdir(exist_ok=True)

    shape1.save_benchmark_shape(cls_path, str(ind_tr[i]).zfill(6) + '-' + shape + '-' + tr + '-', file_fmt=opt.output_fmt, number_fmt='%.5f')
    
    if len(shape1.symmetry_list) > max_symmetries:
        max_symmetries = len(shape1.symmetry_list)

    return shape1, shape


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
        R = 0.5 + 0.5*np.random.rand()
        shape1 = cylinder(R=R, N = 120,conic=conic)
        type_shape['cylinder'].append(ind_tr[i])
    elif shape=='square':
        shape1 = square(N = 120, conic=conic)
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
        R = random_rotation_matrix()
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
    parser.add_argument('--conic_prob', type=float, default=0., help='Probability of occurrence of conic shapes')
    parser.add_argument('--rotation_prob', type=float, default=0.8, help='Probability of occurrence of rotation')
    parser.add_argument('--translation_prob', type=float, default=0.8, help='Probability of occurrence of translation')
    parser.add_argument('--partiality_prob',type=float, default=0.0 , help='Probability of occurrence of partiality')
    parser.add_argument('--partiality_rate',type=float, default=0.0 , help='Ratio of partiality to apply')
    parser.add_argument('--generate_gt_dir', action='store_true', default=False, help='generate separate _gt directory with ground truth information')
    parser.add_argument('--parallel', type=str, default='none', help='Parallelization mechanism for the shape generation loop. Possible values: [none, multiprocessing, multithreading]')

    opt = parser.parse_args()

    if opt.output_fmt not in ['txt', 'npz', 'gz', 'xz']:
        raise Exception("Invalid output format. Valid formats: txt (uncompressed), npz, gz, xz (best)")

    np.random.seed(opt.seed) #Initialize the random seed

    #List of transformations
    transformations = ['clean','uniform','gaussian', 'undersampling', 'undersampling+uniform','undersampling+gaussian']
    #transformations = ['clean']

    #List of shapes
    shapes = ['citrus','m_convexities', 'geometric_petal', 'lemniscate', 'egg_keplero', 'mouth_curve', 'astroid','revolution','square','cylinder']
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
    #print(f'{indices = }')

    '''
    from concurrent import futures
    
    total_error = 0
    
    with futures.ProcessPoolExecutor() as pool:
        for error in pool.map(some_function_call, parameters1, parameters2):
            total_error += error
    '''

    parallel = True

    #For each transformation
    for idxtr, tr in enumerate(tqdm(transformations)):
        #Take the indices for the current transformation
        ind_tr = indices[idxtr*N:(idxtr+1)*N]
        '''
        for i in tqdm(range(N), leave=False):
            shape1, shape = generate_shape(opt, shapes, ind_tr, i, type_shape)

            out_path = Path(opt.output_path)
            out_path.mkdir(exist_ok=True)
            cls_path = out_path # / shape
            cls_path.mkdir(exist_ok=True)

            shape1.save_benchmark_shape(cls_path, str(ind_tr[i]).zfill(6) + '-' + shape + '-' + tr + '-', file_fmt=opt.output_fmt, number_fmt='%.5f')
            
            if len(shape1.symmetry_list) > max_symmetries:
                max_symmetries = len(shape1.symmetry_list)
        '''

        if not parallel:
            for i in tqdm(range(N), leave=False):
                result = generate_and_save_shape(opt, shapes, ind_tr, i, type_shape, max_symmetries)
                print(f'{result = }')
        else:
            from concurrent import futures
    
            #with futures.ProcessPoolExecutor(max_workers=os.cpu_count()*4) as pool:
            with futures.ThreadPoolExecutor (max_workers=os.cpu_count()*4) as pool:
                for i in tqdm(range(N), leave=False):
                    future = pool.submit(generate_and_save_shape, opt, shapes, ind_tr, i, type_shape, max_symmetries)
                    result = future.result()
                    print(f'{result = }')

                '''
                func = partial(generate_and_save_shape, opt, ind_tr, i)
                #results = pool.map(generate_and_save_shape, opt, shapes, ind_tr, i, type_shape, max_symmetries)
                results = pool.map(func, shapes, type_shape, max_symmetries)
                for result in results:
                    print(f'{result = }')
                    total_error += result
                '''
   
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


