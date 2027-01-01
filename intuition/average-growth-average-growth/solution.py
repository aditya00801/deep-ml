def average_growth(factors):
    product = 1
    for f in factors:
        product *= f
    return product ** (1 / len(factors))