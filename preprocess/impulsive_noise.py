from .noisemaker import impulsive_noise, main as make_noise

__all__ = ["impulsive_noise", "main"]


def main(argv=None):
    return make_noise(argv, default_noise="impulsive")


if __name__ == "__main__":
    main()
