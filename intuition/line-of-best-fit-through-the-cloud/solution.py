
import numpy as  np
def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best

    xs = np.array(xs)
    xy = np.array(ys)
    
    
    slope = np.sum(xs * ys) / np.sum(xs * xs)

    return  slope