def parse_inventory(s):
    totals = {}

    for record in s.split(';'):
        record = record.strip()
        if not record:
            continue

        # Splits at the first ':' only; qty is '' if there is no colon
        name, _, qty = record.partition(':')
        name = name.strip()
        if not name:
            continue

        qty = qty.strip()
        totals[name] = totals.get(name, 0) + (int(qty) if qty else 0)

    return [f"{name}={totals[name]}" for name in sorted(totals)]