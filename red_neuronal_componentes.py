import numpy as np


# Defino clase para una capa de la red
class capa:
    # inicio de la clase
    def __init__(self, n_conexiones, n_neuronas, funcion_act, funcion_act_der):

        # inicializo funciones de activacion
        self.act_f = funcion_act
        self.act_f_derivative = funcion_act_der
        # inicializo W y bias
        self.W = np.random.rand(n_conexiones, n_neuronas)*1-1
        self.bias = np.random.rand(1, n_neuronas)*1-1
        # matriz para los W de la capa anterior
        self.previous_W = np.zeros((n_conexiones, n_neuronas))


# Defino una funcion para crear la red
def crea_red_neuronal(funcion, topologia, fa, capas):
    # inicializo una lista para guardar cada capa
    red_neuronal = []
    # recorro cada una de las capas de la arquitectura seleccionada
    for l, _capa in enumerate(topologia[:-1]):
        # Según la variable función defino si la capa tendrá una función de activacion lineal o sigmoide y la agregamos a la red
        if (l < int(capas)):
          if (funcion == 'lineal'):
            red_neuronal.append(
                capa(topologia[l], topologia[l+1], fa.lineal, fa.lineal_derivada))
          else:
            red_neuronal.append(
                capa(topologia[l], topologia[l+1], fa.sigmoide, fa.sigmoide_derivada))
        # Si la capa es la de salida le seteo la funcion de activacion sigmoide y la agregamos a la red
        else:
            red_neuronal.append(
                capa(topologia[l], topologia[l+1], fa.sigmoide, fa.sigmoide_derivada))
    # retorno la red_neuronal
    return red_neuronal


# Funcion para realizar la propagacion hacia adelante
def prop_adelante(red_neuronal, X):
    # inicializo una lista para guardar las salidas de cada capa
    output = [(None, X)]

    # recorro cada una de las capas de la red
    # propagacion hacia adelante
    for l, capa in enumerate(red_neuronal):
        # obtengo la entrada de la capa
        pre_activ = output[-1][1] @ red_neuronal[l].W + red_neuronal[l].bias
        # obtengo la salida de la capa
        post_activ = red_neuronal[l].act_f(pre_activ)
        # agrego la salida a la lista de output
        output.append((pre_activ, post_activ))
    return output


# Funcion para realizar la retropropagacion
def back_propagation(red_neuronal, Y, lr, momentum, cost_f, outputs):
    # retropropagacion
    # inicializo una lista para guardar los errors
    errors = []
    # recorro cada una de las capas de la red en orden inverso
    for l in reversed(range(0, len(red_neuronal))):
        # obtengo  las salidas de de la ultima capa
        pre_activ = outputs[l+1][0]
        post_activ = outputs[l+1][1]
        # trato la ultima capa
        if l == len(red_neuronal)-1:
            # calculo el error
            errors.insert(0, cost_f(post_activ, Y) *
                          red_neuronal[l].act_f_derivative(post_activ))
        # trato las capas ocultas
        else:
            # calculo el error
            errors.insert(0, errors[0] @ W.T *
                          red_neuronal[l].act_f_derivative(post_activ))
        W = red_neuronal[l].W
        # descenso del gradiente
        red_neuronal[l].bias = red_neuronal[l].bias - \
            np.mean(errors[0], axis=0, keepdims=True) * lr

        # guardo pesos anteriores
        previous_W = (outputs[l][1].T @ errors[0] * lr) + \
            (momentum * red_neuronal[l].previous_W)
        # actualizo pesos
        red_neuronal[l].W = red_neuronal[l].W - previous_W
        # actualizo pesos anteriores
        red_neuronal[l].previous_W = previous_W
    return red_neuronal
