def between(square, fx, fy):
    # square: the 4 old pixels around the new one (a 2x2 numpy array): square[0] the top two, square[1] the bottom two
    # fx: how far across the new pixel sits, 0 at the left pixels to 1 at the right ones
    # fy: how far down it sits, 0 at the top pixels to 1 at the bottom ones
    # return the new pixel's brightness
    top = square[0, 0] + fx * (square[0, 1] - square[0, 0])
    bottom = square[1, 0] + fx * (square[1, 1] - square[1, 0])
    return top + fy * (bottom - top)