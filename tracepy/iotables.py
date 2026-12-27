import pandas as pd

def save_optics(geo_params, filename: str):
    """Save geometry to an optics table in csv format.

    Note
    ----
    Directly saves the csv file rather than returning something.

    Parameters
    ----------
    geo_params : list of dictionaries
        Dictionaries correspond to surfaces. A scalar P is a position on
        the Z axis. If D is omitted, the surface has no rotation.
    filename : str
        Output filename.

    """

    rows = []
    coordinates = []
    for surface in geo_params:
        row = surface.copy()
        position = row.pop('P')
        if isinstance(position, (int, float)):
            position = [0., 0., position]
        x, y, z = position
        alpha, beta, gamma = row.pop('D', [0., 0., 0.])
        rows.append(row)
        coordinates.append((x, y, z, alpha, beta, gamma))

    table = pd.DataFrame(rows)
    columns = ['X', 'Y', 'Z', 'Alpha', 'Beta', 'Gamma']
    table[columns] = pd.DataFrame(coordinates, index=table.index, columns=columns)
    table.to_csv(filename)
