import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

PIXEL_COUNT = 100

def lattice_to_conv(atoms, save=False, save_no=0):
    fig, ax = plt.subplots(figsize=(1, 1), dpi=PIXEL_COUNT)
    ax.axis('off')

    #atoms = [(-3.5,-2.6), (-2.5,-2.6), (-0.5,-2.6), (0.5,-2.6), (2.5,-2.6), (3.5,-2.6), (-4,-1.734), (-2,-1.734), (-1,-1.734), (1,-1.734), (2,-1.734), (4,-1.734), (-3.5,-0.8679999), (-2.5,-0.8679999), (-0.5,-0.8679999), (0.5,-0.8679999), (2.5,-0.8679999), (3.5,-0.8679999), (-4,-0.001999855), (-2,-0.001999855), (-1,-0.001999855), (1,-0.001999855), (2,-0.001999855), (4,-0.001999855), (-3.5,0.8640001), (-2.5,0.8640001), (-0.5,0.8640001), (0.5,0.8640001), (2.5,0.8640001), (3.5,0.8640001), (-4,1.73), (-2,1.73), (-1,1.73), (1,1.73), (2,1.73), (4,1.73), (-3.5,2.5960002), (-2.5,2.5960002), (-0.5,2.5960002), (0.5,2.5960002), (2.5,2.5960002), (3.5,2.5960002), ]
    
    xs = [p[0] for p in atoms]
    ys = [p[1] for p in atoms]
    #ax.scatter(xs,ys,color='Black',s=10)

    for i in range(len(atoms)):
        for j in range(i+1,len(atoms)):
            dx = atoms[i][0] - atoms[j][0]
            dy = atoms[i][1] - atoms[j][1]
            dist_sqr = dx**2 + dy**2
            if dist_sqr <= 1.5:
                ax.plot([atoms[i][0],atoms[j][0]],[atoms[i][1],atoms[j][1]],color="Black")
                
    fig.canvas.draw()
    
    if save:
        fig.savefig("lattice" + str(save_no) + ".png")
        
    pixel_matrix = np.asarray(fig.canvas.buffer_rgba())
    plt.close()
    
    lattice = [[0 for i in range(PIXEL_COUNT)] for j in range(PIXEL_COUNT)]

    for i in range(PIXEL_COUNT):
        for j in range(PIXEL_COUNT):
            p = pixel_matrix[i][j]
            lattice[i][j] = 1- (float(p[0])+float(p[1])+float(p[2]))/(255*3)
            
    lattice_ver = [[0 for i in range(PIXEL_COUNT-3)] for j in range(PIXEL_COUNT-3)]
    lattice_hor = [[0 for i in range(PIXEL_COUNT-3)] for j in range(PIXEL_COUNT-3)]
    lattice_dg1 = [[0 for i in range(PIXEL_COUNT-3)] for j in range(PIXEL_COUNT-3)]
    lattice_dg2 = [[0 for i in range(PIXEL_COUNT-3)] for j in range(PIXEL_COUNT-3)]

    kernel_ver = [[-1,2,-1],[-1,2,-1],[-1,2,-1]]
    kernel_hor = [[-1,-1,-1],[2,2,2],[-1,-1,-1]]
    kernel_dg1 = [[2,-1,-1],[-1,2,-1],[-1,-1,2]]
    kernel_dg2 = [[-1,-1,2],[-1,2,-1,],[2,-1,-1]]

    for i in range(PIXEL_COUNT-3):
        for j in range(PIXEL_COUNT-3):
            for k in range(3):
                for l in range(3):
                    lattice_ver[i][j] += (kernel_ver[k][l]/9.0)*lattice[i+k][j+l]
                    lattice_hor[i][j] += (kernel_hor[k][l]/9.0)*lattice[i+k][j+l]
                    lattice_dg1[i][j] += (kernel_dg1[k][l]/9.0)*lattice[i+k][j+l]
                    lattice_dg2[i][j] += (kernel_dg2[k][l]/9.0)*lattice[i+k][j+l]
            lattice_ver[i][j] = np.max([lattice_ver[i][j],0])
            lattice_hor[i][j] = np.max([lattice_hor[i][j],0])    
            lattice_dg1[i][j] = np.max([lattice_dg1[i][j],0])    
            lattice_dg2[i][j] = np.max([lattice_dg2[i][j],0])    
              
    return [lattice_ver, lattice_hor, lattice_dg1, lattice_dg2]
    
def conv_to_str(conv):
    lattice_ver, lattice_hor, lattice_dg1, lattice_dg2 = conv
    conv_str = ""
    for i in range(PIXEL_COUNT-3):
        for j in range(PIXEL_COUNT-3):
            conv_str += str(lattice_ver[i][j]) + " "
    for i in range(PIXEL_COUNT-3):
        for j in range(PIXEL_COUNT-3):
            conv_str += str(lattice_hor[i][j]) + " "
    for i in range(PIXEL_COUNT-3):
        for j in range(PIXEL_COUNT-3):
            conv_str += str(lattice_dg1[i][j]) + " "
    for i in range(PIXEL_COUNT-3):
        for j in range(PIXEL_COUNT-3):
            conv_str += str(lattice_dg2[i][j]) + " "
    return conv_str
    
def save_to_file(atoms,filename):
    arrs = [np.array(m, dtype=np.float32) for m in lattice_to_conv(atoms)]
    
    normalized_arrs= []
    for arr in arrs:
        arr_min, arr_max = arr.min(), arr.max()
        normalized_arrs.append((arr - arr_min) / (arr_max - arr_min))
           
    #Cyan Channel is for the convolution with the vertical kernel
    #Magneta Channel is for the convolution with the horizontal kernel
    #Yellow Channel is for the convolution with the first diagonal kernel
    #K/Black Channel is for the convolution with the second diagonal kernel
    
    C, M, Y, K = normalized_arrs
    
    R = (1.0 - C) * (1.0 - K)
    G = (1.0 - M) * (1.0 - K)
    B = (1.0 - Y) * (1.0 - K)
    
    rgb_img = np.stack([R, G, B], axis=-1)
    rgb_img = np.clip(rgb_img * 255.0, 0, 255).astype(np.uint8)
    image = Image.fromarray(rgb_img)
    image.save(filename)

    
lattice_coords = open("training_lattices_coords.txt","r").read().split("\n")
lattice_convs = open("training_lattices_convs.txt","w")
count = 1

for line in lattice_coords:
    values = line.split(",")
    if values[-1]=="":
        values.pop()
    atoms = [(float(values[2*i]),float(values[2*i+1])) for i in range(len(values)//2)]  

    if count % 10 ==0:
        save_to_file(atoms,"lattice_conv_" + str(count) + ".png")
        
    conv = lattice_to_conv(atoms)
    conv_str = conv_to_str(conv)
    lattice_convs.write(conv_str)
    lattice_convs.write("\n")
    print("Converted",count,"lattices")
    count += 1
    
