import numpy as np

def run_etl(csv_text):
    # Extract: split into stripped fields, ignoring blank lines
    rows = [[field.strip() for field in line.split(',')]
            for line in csv_text.splitlines() if line.strip()]
    if not rows:
        return []

    header, *body = rows
    body = [row for row in body if len(row) == len(header)]
    if not body:
        return []

    data = np.array(body)
    users = data[:, header.index('user_id')]
    events = data[:, header.index('event_type')]
    raw_values = data[:, header.index('value')]

    # Transform: filter purchases
    mask = events == 'purchase'
    users, raw_values = users[mask], raw_values[mask]

    # Convert, marking invalid values as NaN
    def to_float(x):
        try:
            return float(x)
        except ValueError:
            return np.nan

    values = np.array([to_float(x) for x in raw_values], dtype=float)
    valid = np.isfinite(values)
    users, values = users[valid], values[valid]

    # Aggregate: unique() also returns the user IDs in sorted order
    ids, group = np.unique(users, return_inverse=True)
    totals = np.bincount(group, weights=values)

    # Load: convert back to plain Python types
    return list(zip(ids.tolist(), totals.tolist()))