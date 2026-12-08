from .noisemaker import gaussian_noise, main as make_noise

__all__ = ["gaussian_noise", "main"]


def main(argv=None):
    return make_noise(argv, default_noise="gaussian")


if __name__ == "__main__":
    main()
