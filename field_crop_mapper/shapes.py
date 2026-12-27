"""Shapefile read and write (GeoPandas)."""

def read(path, crs):
    import geopandas as gpd
    g = gpd.read_file(path)
    if crs and g.crs:
        g = g.to_crs(crs)
    out = []
    for n, row in enumerate(g.itertuples(index=False), 1):
        rec = row._asdict(); geom = rec.pop('geometry')
        if geom is None:
            continue
        for part in getattr(geom, 'geoms', [geom]):
            attrs = {k: ('' if v is None or v != v else str(v)) for k, v in rec.items()}
            name = attrs.pop('plot_id', '') or attrs.pop('name', '') or str(n)
            out.append(dict(name=name, crop=attrs.pop('crop', ''), attrs=attrs, pts=[list(c[:2]) for c in part.exterior.coords][:-1]))
    return out

def write(path, crs, shapes):
    import geopandas as gpd
    from shapely.geometry import Polygon
    rows = [dict(plot_id=s['name'], crop=s.get('crop', ''), **s.get('attrs', {})) for s in shapes]
    g = gpd.GeoDataFrame(rows, geometry=[Polygon(s['pts']) for s in shapes], crs=crs or None)
    g.to_file(path)
