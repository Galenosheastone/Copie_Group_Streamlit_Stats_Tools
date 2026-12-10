"""Private subprocess entrypoint for optional Plotly PNG rendering."""
import sys


def main():
    import plotly.io as pio
    figure=pio.from_json(sys.stdin.buffer.read().decode())
    sys.stdout.buffer.write(figure.to_image(format="png"))


if __name__ == "__main__":
    main()
