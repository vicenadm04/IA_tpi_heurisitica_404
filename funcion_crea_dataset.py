import numpy as np
import math
import random
from dataset_gen import patron_B, patron_D, patron_F, pat_dist

# Funcion que devuelve una distorsion aleatoria para un patron
def random_distorsion_set(a, b):
    rand = random.randrange(a, b)
    if (rand < 10):
        return float('0.0' + str(rand))
    else:
        return float('0.' + str(rand))


# Funcion para generar el dataset
def crear_dataset(n_ejemplos, arraypatron):
    # porcentaje de ejemplos para entrenamiento
    porcentaje_entrenamineto = round(n_ejemplos * 0.7)
    porcentaje_entrenamineto_sin_distorsion = round(
        porcentaje_entrenamineto * 0.1)
    porcentaje_entrenamineto_con_distorsion = round(
        porcentaje_entrenamineto * 0.9)
    porcentaje_prueba = round(n_ejemplos * 0.2)  # porcentaje de prueba
    porcentaje_validacion = round(n_ejemplos * 0.1)  # porcentaje de validacion
    # creo el dataset de entrenamiento representativo del 70% de los datos
    array_dist_data = []
    array_real_data = []
    array_data_test = []
    array_data_esp_test = []
    array_data_validation = []
    array_data_esp_validation = []
    # Datos de entrenamiento sin distorsion
    # Patron B
    for i in range(round(porcentaje_entrenamineto_sin_distorsion*0.33)):
        dist_patron = arraypatron[0]
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_dist_data.append(dist_patron)
        array_real_data.append([1, 0, 0])
    # Patron F
    for i in range(round(porcentaje_entrenamineto_sin_distorsion*0.33)):
        dist_patron = arraypatron[1]
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_dist_data.append(dist_patron)
        array_real_data.append([0, 1, 0])
    # Patron D
    for i in range(round(porcentaje_entrenamineto_sin_distorsion*0.33)):
        dist_patron = arraypatron[2]
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_dist_data.append(dist_patron)
        array_real_data.append([0, 0, 1])
    # Datos de entrenamiento con distorsion
    # Patron B
    for i in range(round(porcentaje_entrenamineto_con_distorsion*0.33)):
        dist_patron = pat_dist(
            arraypatron[0], random_distorsion_set(0, 30))
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_dist_data.append(dist_patron)
        array_real_data.append([1, 0, 0])
    # Patron F
    for i in range(round(porcentaje_entrenamineto_con_distorsion*0.33)):
        dist_patron = pat_dist(
            arraypatron[1], random_distorsion_set(0, 30))
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_dist_data.append(dist_patron)
        array_real_data.append([0, 1, 0])
    # Patron D
    for i in range(round(porcentaje_entrenamineto_con_distorsion*0.33)):
        dist_patron = pat_dist(
            arraypatron[2], random_distorsion_set(0, 30))
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_dist_data.append(dist_patron)
        array_real_data.append([0, 0, 1])
    # Datos de prueba
    # Patron B
    for i in range(round(porcentaje_prueba*0.33)):
        dist_patron = pat_dist(
            arraypatron[0], random_distorsion_set(0, 30))
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_data_test.append(dist_patron)
        array_data_esp_test.append([1, 0, 0])
    # Patron F
    for i in range(round(porcentaje_prueba*0.33)):
        dist_patron = pat_dist(
            arraypatron[1], random_distorsion_set(0, 30))
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_data_test.append(dist_patron)
        array_data_esp_test.append([0, 1, 0])
    # Patron D
    for i in range(round(porcentaje_prueba*0.33)):
        dist_patron = pat_dist(
            arraypatron[2], random_distorsion_set(0, 30))
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_data_test.append(dist_patron)
        array_data_esp_test.append([0, 0, 1])
    # Datos de validacion
    # Patron B
    for i in range(round(porcentaje_validacion*0.33)):
        dist_patron = pat_dist(
            arraypatron[0], random_distorsion_set(0, 30))
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_data_validation.append(dist_patron)
        array_data_esp_validation.append([1, 0, 0])
    # Patron F
    for i in range(round(porcentaje_validacion*0.33)):
        dist_patron = pat_dist(
            arraypatron[1], random_distorsion_set(0, 30))
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_data_validation.append(dist_patron)
        array_data_esp_validation.append([0, 1, 0])
    # Patron D
    for i in range(round(porcentaje_validacion*0.33)):
        dist_patron = pat_dist(
            arraypatron[2], random_distorsion_set(0, 30))
        dist_patron = np.array(dist_patron)
        dist_patron = dist_patron.ravel()
        array_data_validation.append(dist_patron)
        array_data_esp_validation.append([0, 0, 1])
    return [array_dist_data, array_real_data, array_data_test, array_data_esp_test, array_data_validation, array_data_esp_validation]


# Funcion para generar los txt de los datasets
def guardar_datos():
    datos = crear_dataset(100, [patron_B, patron_F, patron_D])
    datos_entrada = np.array(datos[0])
    datos_salida = np.array(datos[1])
    datos_prueba = np.array(datos[2])
    datos_salida_prueba = np.array(datos[3])
    datos_validacion = np.array(datos[4])
    datos_salida_validacion = np.array(datos[5])
    np.savetxt(
        "datasets/100/10_validacion/entrenamiento/entrada_entrenamiento.txt", datos_entrada)
    np.savetxt(
        "datasets/100/10_validacion/entrenamiento/salida_entrenamiento.txt", datos_salida)
    np.savetxt(
        "datasets/100/10_validacion/test/entrada_test.txt", datos_prueba)
    np.savetxt(
        "datasets/100/10_validacion/test/salida_test.txt", datos_salida_prueba)
    np.savetxt(
        "datasets/100/10_validacion/validacion/entrada_validacion.txt", datos_validacion)
    np.savetxt(
        "datasets/100/10_validacion/validacion/salida_validacion.txt", datos_salida_validacion)




