import numpy as  np 

def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    actual = np.array(actual)
    forecast =  np.array(forecast)

    return np.square(np.subtract(actual, forecast)).mean()