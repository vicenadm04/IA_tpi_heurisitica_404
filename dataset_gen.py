import numpy as np
import math
import random
import os

# Entrada patron B --> salida deseada [1, 0, 0]
patron_B = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 1, 1, 1, 1, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 1, 1, 1, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
]
# Entada patron D --> salida deseada [0, 0, 1]
patron_D = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 1, 1, 1, 1, 1, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 1, 1, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
]
# Entrada Patron F --> salida deseada [0, 1, 0]
patron_F = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 1, 1, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
]

# Funcion que sirve para mover una posición a otra aleatoria 
def cambio_posicion_random(pos1, pos2):
    array = [
        [pos1 + 1, pos2],
        [pos1 - 1, pos2],
        [pos1, pos2 + 1],
        [pos1, pos2 - 1]
    ]
    r = random.randint(0, 3)
    return array[r]


# Funcion para generar el patron distorsionado segun el porcentaje de distorsion
def pat_dist(patron, porcentaje):

    count_char = 0
    total_posicion_a_modif = []
    for i in range(len(patron) - 1):
        for j in range(len(patron[i]) - 1):
            posicion_caracter = []
            if (patron[i][j] == 1):
                count_char += 1
                posicion_caracter.append(i)
                posicion_caracter.append(j)
                total_posicion_a_modif.append(posicion_caracter)

    num_celdas_modif = math.ceil(count_char * porcentaje)

    for i in range(num_celdas_modif):
        pos_total = random.randint(0, len(total_posicion_a_modif) - 1)
        pos_0 = total_posicion_a_modif[pos_total][0]
        pos_1 = total_posicion_a_modif[pos_total][1]
        patron[pos_0][pos_1] = 0
        nueva_pos = cambio_posicion_random(pos_0, pos_1)
        patron[nueva_pos[0]][nueva_pos[1]] = 1
        total_posicion_a_modif.pop(pos_total)
    return patron



# Funcion para cargar los datos de los txt
def cargar_datos(n_ejemplos, porcentaje_validacion):
    datos_entrada = np.loadtxt(
        os.path.dirname(os.path.abspath(__file__)) + "/datasets/"+str(n_ejemplos)+"/"+str(porcentaje_validacion)+"_validacion/entrenamiento/entrada_entrenamiento.txt")
    datos_salida = np.loadtxt(
        os.path.dirname(os.path.abspath(__file__)) + "/datasets/"+str(n_ejemplos)+"/"+str(porcentaje_validacion)+"_validacion/entrenamiento/salida_entrenamiento.txt")
    datos_prueba = np.loadtxt(os.path.dirname(os.path.abspath(__file__)) + "/datasets/"+str(n_ejemplos)+"/" +
                              str(porcentaje_validacion)+"_validacion/test/entrada_test.txt")
    datos_salida_prueba = np.loadtxt(
        os.path.dirname(os.path.abspath(__file__)) + "/datasets/"+str(n_ejemplos)+"/"+str(porcentaje_validacion)+"_validacion/test/salida_test.txt")
    datos_validacion = np.loadtxt(
        os.path.dirname(os.path.abspath(__file__)) + "/datasets/"+str(n_ejemplos)+"/"+str(porcentaje_validacion)+"_validacion/validacion/entrada_validacion.txt")
    datos_salida_validacion = np.loadtxt(
        os.path.dirname(os.path.abspath(__file__)) + "/datasets/"+str(n_ejemplos)+"/"+str(porcentaje_validacion)+"_validacion/validacion/salida_validacion.txt")
    return [datos_entrada, datos_salida, datos_prueba, datos_salida_prueba, datos_validacion, datos_salida_validacion]
