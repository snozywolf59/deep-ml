def scores(movies, taste):
    # movies: the catalogue (a numpy array), one row per movie: how much of each genre it has
    # taste: how much you like each genre (a numpy array), the same genres in the same order
    # return how much you'll enjoy each movie: one score per movie
    ans = []
    for m in movies:
        x = sum([a * b for a, b in zip(m, taste)])
        ans.append(x)
    return ans