import numpy as np
from red_neuronal_componentes import back_propagation, prop_adelante


# Funcion para obtener la precision de la red a lo largo de las epocas
def getPrecision(red_neuronal, X, Y, umbral):
    correct = 0
    for x, y in zip(X, Y):
        x = np.atleast_2d(x)
        y = np.atleast_2d(y)

        predecir_salida = prop_adelante(red_neuronal, x)
        predecir_letra = obtiene_letra(predecir_salida[-1][1], umbral)
        letra_real = obtiene_letra(y, 0.99)
        if predecir_letra[0] == letra_real[0]:
            correct += 1

    precision = round((correct/len(Y)) * 100, 5)
    return precision


# Funcion para obtener el error cuadratico medio del conjunto de validacion a lo largo de las epocas
def getMSE(red_neuronal, X, Y, umbral):
    mse = 0
    for x, y in zip(X, Y):
        x = np.atleast_2d(x)
        y = np.atleast_2d(y)

        predecir_salida = prop_adelante(red_neuronal, x)
        predecir_letra = obtiene_letra(predecir_salida[-1][1], umbral)
        letra_real = obtiene_letra(y, 0.99)

        mse += (predecir_letra[1] - letra_real[1])**2
    mse = round(mse / len(Y), 5)
    return mse


# Funcion para obtener el error de validacion de entrenamiento y validacion
def get_validacion_test_error(red_neuronal, X, Y, umbral):
    error = 0
    for x, y in zip(X, Y):
        x = np.atleast_2d(x)
        y = np.atleast_2d(y)

        predecir_salida = prop_adelante(red_neuronal, x)
        predecir_letra = obtiene_letra(predecir_salida[-1][1], umbral)
        letra_real = obtiene_letra(y, 0.99)

        error += ((letra_real[1] - predecir_letra[1])**2)/2
    error = round(error / len(Y), 5)
    return error


# Función para contar los aciertos de un conjunto 
def contar_aciertos(red_neuronal, X, Y, umbral):
    aciertos = 0
    total = len(Y)
    for x, y in zip(X, Y):
        x = np.atleast_2d(x)
        y = np.atleast_2d(y)

        out = prop_adelante(red_neuronal, x)
        pred = obtiene_letra(out[-1][1], umbral)        # (letra, prob)
        real = obtiene_letra(y, 0.99)                   # (letra, prob)

        if pred[0] == real[0]:
            aciertos += 1
    porc = (aciertos / total) * 100 if total > 0 else 0.0
    return aciertos, round(porc, 2)


# Funcion para entrenar la red una sola vez
def entrena_red(red_neuronal, X, Y, lr, momento, cost_f):
    salida = prop_adelante(red_neuronal, X)
    red_neuronal = back_propagation(red_neuronal, Y, lr, momento, cost_f, salida)
    return red_neuronal


# Función de entrenamiento 
def entrenamiento(epochs, red_neuronal, X, Y, X_val, Y_val, X_test, Y_test,
             lr, momento, fa, umbral, desired_precision):
    x1 = np.atleast_2d(X[0])
    y1 = np.atleast_2d(Y[0])

    final_precision = []
    final_mse = []
    final_training_error = []
    final_validating_error = []

    # Entrenamos por primera vez
    entrenam_red_neuronal = entrena_red(red_neuronal, x1, y1, lr, momento, fa.costo_derivada)

    # Entrenamos por epocas
    for epoch in range(epochs):
        for x, y in zip(X, Y):
            x = np.atleast_2d(x)
            y = np.atleast_2d(y)
            entrenam_red_neuronal = entrena_red(entrenam_red_neuronal, x, y, lr, momento, fa.costo_derivada)

        # Métricas por época
        precision = getPrecision(entrenam_red_neuronal, X, Y, umbral)
        mse = getMSE(entrenam_red_neuronal, X_val, Y_val, umbral)
        training_error = get_validacion_test_error(entrenam_red_neuronal, X, Y, umbral)
        validating_error = get_validacion_test_error(entrenam_red_neuronal, X_val, Y_val, umbral)

        final_precision.append([epoch, precision])
        final_mse.append([epoch, mse])
        final_training_error.append([epoch, training_error])
        final_validating_error.append([epoch, validating_error])

        if precision >= desired_precision:
            break

    # Métrica final en test
    mseTest = getMSE(entrenam_red_neuronal, X_test, Y_test, umbral)

    # Aciertos en test
    aciertos, porcentaje_aciertos = contar_aciertos(entrenam_red_neuronal, X_test, Y_test, umbral)
    # (opcional) print de consola:
    print(f"Aciertos test: {aciertos}/{len(Y_test)} ({porcentaje_aciertos:.1f}%)")

    return [
        entrenam_red_neuronal,
        final_precision,
        final_mse,
        mseTest,
        final_training_error,
        final_validating_error,
        aciertos,
        porcentaje_aciertos,
    ]


# Funcion para predecir un ejemplo
def predecir(entrenam_red_neuronal, patron):
    patron = np.atleast_2d(patron)
    result = prop_adelante(entrenam_red_neuronal, patron)
    return obtiene_letra(result[-1][1], 0.5)


# Funcion para obtener la letra a la que pertenece un patron
def obtiene_letra(salida, umbral):
    """
    salida: matriz 1x3 con activaciones de salida para B, F, D
    devuelve una tupla (letra, probabilidad_maxima)
    """
    # Aseguramos forma 2D
    salida = np.atleast_2d(salida)

    mapeo = [
        ("B", float(salida[0][0])),
        ("F", float(salida[0][1])),
        ("D", float(salida[0][2])),
    ]

    # Tomamos la mayor activación
    letra, prob = max(mapeo, key=lambda t: t[1])

    # umbral se usa para tu pipeline actual (p/consistencia con otras funciones)
    # pero la clasificación se decide por la mayor activación
    return (letra, prob)
