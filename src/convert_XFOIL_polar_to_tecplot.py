"""Convert XFOIL/MSES polar text files to Tecplot data files.

A single polar can be converted with extract_polar(); extract_all_polars()
merges every matching polar in a folder into one Tecplot file, one ZONE per
polar.
"""
from pathlib import Path


TECPLOT_HEADERS = {
    'XFOIL': 'VARIABLES = "Alpha", "CL", "CD", "CDp", "CM", "Top_Xtr", "Bot_Xtr"\n',
    'MSES': 'VARIABLES = "Alpha", "CL", "CD", "CM", "CDw", "CDv", "CDp", "Mach", "Re", "Top_Xtr", "Bot_Xtr"\n',
}

DATA_LAYOUT = {
    'XFOIL': (12, 7),
    'MSES': (13, 11),
}


def get_data_point(line, a, b):
    line_array = line.split()

    # extract alfa, cl, and cd
    data1 = line_array[0:a]

    # extract cm, Top_Xtr, and Bot_Xtr
    data2 = line_array[b::]

    # map variable from string to float
    data = list(map(float, data1+data2))
    return data


def get_global_vars(lines):
    # solver line
    s_line = lines[1].split()

    if 'XFOIL' in s_line:
        solver = 'XFOIL'
    elif 'MSES' in s_line:
        solver = 'MSES'
    else:
        raise ValueError('UNKNOWN POLAR FILE!')

    # global var line
    g_line = lines[8].split()
    Mach = float(g_line[2])
    Re = float(g_line[5]) * 10 ** float(g_line[7])
    Ncrit = float(g_line[10])

    return solver, Mach, Re, Ncrit


def read_polar(polar_file):
    """Parse one XFOIL/MSES polar file.

    Returns (solver, Mach, Re, Ncrit, data_rows).
    """
    with open(polar_file, 'r') as f:
        lines = f.readlines()

    solver, Mach, Re, Ncrit = get_global_vars(lines)
    start_idx, n_row = DATA_LAYOUT[solver]

    data_rows = []
    for entry in lines[start_idx:]:
        data = entry.split()
        try:
            data = [float(var) for var in data]
        except ValueError:
            continue
        if len(data) == n_row:
            data_rows.append(data)

    data_rows.sort()
    return solver, Mach, Re, Ncrit, data_rows


def _write_zone(f, zone_name, data_rows):
    zone_name = zone_name.replace('"', "'")
    f.write(f'ZONE T="{zone_name}", I={len(data_rows)}, F=POINT\n')
    for row in data_rows:
        # extra clause to account for Re
        formatted_row = "\t".join([f"{val:.5f}" if abs(val) < 100 else f"{val:.3E}" for val in row])
        f.write(formatted_row + "\n")


def extract_polar(polar_file, tecplot_file):
    """Convert one polar file to a single-zone Tecplot file."""
    solver, _, _, _, data_rows = read_polar(polar_file)
    if not data_rows:
        raise ValueError(f'No polar data found in {polar_file}')

    with open(tecplot_file, 'w') as f:
        f.write(TECPLOT_HEADERS[solver])
        _write_zone(f, Path(polar_file).stem, data_rows)

    return


def extract_all_polars(polar_folder, tecplot_file, pattern='*.txt'):
    """Merge every matching polar in polar_folder into one Tecplot file.

    Each polar becomes a separate ZONE named after its filename stem. Files
    without data are skipped; all remaining files must share the same solver
    because the Tecplot variable header depends on it.

    Returns the number of zones written.
    """
    polar_folder = Path(polar_folder)
    tecplot_file = Path(tecplot_file)
    output_path = tecplot_file.resolve()

    polar_files = sorted(
        path for path in polar_folder.glob(pattern)
        if path.is_file()
        and path.resolve() != output_path
        and not path.name.endswith('_bl.txt')
    )
    if not polar_files:
        raise FileNotFoundError(f'No polar files matching "{pattern}" found in {polar_folder}')

    polars = []
    solver = None
    for polar_file in polar_files:
        try:
            file_solver, _, _, _, data_rows = read_polar(polar_file)
        except (IndexError, ValueError) as exc:
            print(f'Skipping {polar_file.name}: could not parse polar ({exc})')
            continue
        if not data_rows:
            print(f'Skipping {polar_file.name}: no polar data')
            continue
        if solver is None:
            solver = file_solver
        elif file_solver != solver:
            raise ValueError(
                f'Cannot merge {file_solver} and {solver} polars into one Tecplot file '
                f'({polar_file})')
        polars.append((polar_file, data_rows))

    if not polars:
        raise ValueError(f'No polar data found in {polar_folder}')

    tecplot_file.parent.mkdir(parents=True, exist_ok=True)
    with open(tecplot_file, 'w') as f:
        f.write(TECPLOT_HEADERS[solver])
        for polar_file, data_rows in polars:
            _write_zone(f, polar_file.stem, data_rows)

    return len(polars)
