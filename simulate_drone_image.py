"""
Drone Image Simulator
======================
Injects GPS EXIF metadata into any image to simulate a drone capture.

Usage:
    python simulate_drone_image.py input.jpg --lat 41.3275 --lon 19.8187 --alt 100
    python simulate_drone_image.py input.jpg --lat 41.3275 --lon 19.8187 --alt 100 -o output.jpg
"""

import argparse
import piexif
import struct
from PIL import Image


def _to_rational(value):
    """Convert a float to a EXIF rational (tuple of two ints)."""
    # Multiply by 10000 for precision, store as numerator/denominator
    if value < 0:
        value = -value
    denom = 10000000
    numer = int(value * denom)
    return (numer, denom)


def _degrees_to_dms_rational(deg):
    """Convert decimal degrees to EXIF DMS rational format."""
    d = int(deg)
    m_full = (deg - d) * 60
    m = int(m_full)
    s = (m_full - m) * 60

    return (
        (d, 1),
        (m, 1),
        (int(s * 10000), 10000)
    )


def inject_gps_exif(input_path, output_path, lat, lon, altitude):
    """
    Writes GPS EXIF data into an image file.

    Args:
        input_path (str): Path to source image
        output_path (str): Path to save the result
        lat (float): Latitude in decimal degrees
        lon (float): Longitude in decimal degrees
        altitude (float): Altitude in meters
    """
    img = Image.open(input_path)

    # Build GPS IFD
    gps_ifd = {
        piexif.GPSIFD.GPSVersionID: (2, 3, 0, 0),
        piexif.GPSIFD.GPSLatitudeRef: 'N' if lat >= 0 else 'S',
        piexif.GPSIFD.GPSLatitude: _degrees_to_dms_rational(abs(lat)),
        piexif.GPSIFD.GPSLongitudeRef: 'E' if lon >= 0 else 'W',
        piexif.GPSIFD.GPSLongitude: _degrees_to_dms_rational(abs(lon)),
        piexif.GPSIFD.GPSAltitudeRef: 0,  # Above sea level
        piexif.GPSIFD.GPSAltitude: _to_rational(altitude),
    }

    exif_dict = {"GPS": gps_ifd, "0th": {}, "Exif": {}, "1st": {}}
    exif_bytes = piexif.dump(exif_dict)

    img.save(output_path, exif=exif_bytes)
    print(f"Saved: {output_path}")
    print(f"  GPS: {lat:.6f}, {lon:.6f}")
    print(f"  Altitude: {altitude}m")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Inject GPS EXIF data into an image to simulate a drone capture.'
    )
    parser.add_argument('input', help='Input image file')
    parser.add_argument('--lat', type=float, required=True, help='Latitude (decimal degrees)')
    parser.add_argument('--lon', type=float, required=True, help='Longitude (decimal degrees)')
    parser.add_argument('--alt', type=float, default=100, help='Altitude in meters (default: 100)')
    parser.add_argument('-o', '--output', default=None, help='Output file (default: drone_<input>)')

    args = parser.parse_args()
    output = args.output or f"drone_{args.input}"

    inject_gps_exif(args.input, output, args.lat, args.lon, args.alt)
