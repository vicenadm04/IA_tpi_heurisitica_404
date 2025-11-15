#from tkinter import *
import numpy as np
from dataset_gen import cargar_datos
from dataset_gen import cargar_datos, patron_B, patron_D, patron_F
import os


# Funcion para armar la arquitectura de la red segun la seleccion del usuario
def crear_arquitectura(opciones):
    n_capas = int(opciones[1])
    n_neuronas = int(opciones[2])
    arquitectura = np.zeros(n_capas + 2, dtype=int)
    for i in range(len(arquitectura)):
        if i == 0:
            arquitectura[i] = 100
        elif i == len(arquitectura) - 1:
            arquitectura[i] = 3
        else:
            arquitectura[i] = n_neuronas
    return list(arquitectura)


# Funcion para obtener el dataset que selecciono el usuario
def getDataset(opciones):
    # mapa de datasets
    datasets = {
        '100_10validacion': (100, 10),
        '100_20validacion': (100, 20),
        '100_30validacion': (100, 30),
        '500_10validacion': (500, 10),
        '500_20validacion': (500, 20),
        '500_30validacion': (500, 30),
        '1000_10validacion': (1000, 10),
        '1000_20validacion': (1000, 20),
        '1000_30validacion': (1000, 30)
    }
    # si el dataset que recibo es igual a la clave del mapa retorno el valor
    for key in datasets:
        if key == opciones[0]:
            data = datasets[key]
    dataset = cargar_datos(data[0], data[1])
    return dataset


# Función para tratar ejemplo de entrada
def tratarEntrada(arreglo):
    patron = np.array(arreglo).ravel()
    return patron


# Funcion para devolver el patron seleccionado por el usuario
def getPatron(opciones):
    # mapa de patrones
    patrones = {
        'Patron B': patron_B,
        'Patron D': patron_D,
        'Patron F': patron_F,
    }
    # si el patron que recibo es igual a la clave del mapa retorno el valor
    for key in patrones:
        if key == opciones:
            patron = patrones[key]
    return patron
