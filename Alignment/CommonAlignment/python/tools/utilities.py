
def cache(function):
    cache = {}
    def newfunction(*args, **kwargs):
        try:
            return cache[args, tuple(sorted(kwargs.items()))]
        except TypeError:
            print(args, tuple(sorted(kwargs.items())))
            raise
        except KeyError:
            cache[args, tuple(sorted(kwargs.items()))] = function(*args, **kwargs)
            return newfunction(*args, **kwargs)
    newfunction.__name__ = function.__name__
    return newfunction
