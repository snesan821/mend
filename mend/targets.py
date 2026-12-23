"""Named S3 endpoints, raw ZYX shapes, voxel pitches in µm and exclusive z ceilings.

Checked against public array headers and scan metadata on December 16, 2026.
Compatibility options here grant no data rights. See the guide before using a scan.
"""
from recto.volume import HOST


def targets():
    return {
        "PHerc0009B": dict(
            url=HOST + "PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[9598, 7837, 7837], pixel_um=8.64, exclude_z=None),
        "PHerc0009B-20250820154339": dict(
            url=HOST + "PHerc0009B/volumes/20250820154339-2.401um-0.3m-77keV-masked.zarr/0",
            shape_zyx=[29112, 28259, 28259], pixel_um=2.401, exclude_z=None),
        "PHerc0125": dict(
            url=HOST + "PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[20840, 8387, 8387], pixel_um=9.362, exclude_z=13893),
        "PHerc0139": dict(
            url=HOST + "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[20974, 6621, 6621], pixel_um=9.362, exclude_z=None),
        "PHerc0139-20250820105138": dict(
            url=HOST + "PHerc0139/volumes/20250820105138-2.403um-0.2m-77keV-masked.zarr/0",
            shape_zyx=[19393, 26105, 26105], pixel_um=2.403, exclude_z=None),
        "PHerc0139-20250822062710": dict(
            url=HOST + "PHerc0139/volumes/20250822062710-2.403um-0.2m-77keV-masked.zarr/0",
            shape_zyx=[15137, 26061, 26061], pixel_um=2.403, exclude_z=None),
        "PHerc0139-20251107132835": dict(
            url=HOST + "PHerc0139/volumes/20251107132835-9.362um-1.2m-113keV-pag0-masked.zarr/0",
            shape_zyx=[20961, 6621, 6621], pixel_um=9.362, exclude_z=None),
        "PHerc0139-20251107135911": dict(
            url=HOST + "PHerc0139/volumes/20251107135911-9.362um-1.2m-113keV-pag50-masked.zarr/0",
            shape_zyx=[20961, 6621, 6621], pixel_um=9.362, exclude_z=None),
        "PHerc0139-20260102150214": dict(
            url=HOST + "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/0",
            shape_zyx=[76953, 26511, 26511], pixel_um=2.399, exclude_z=None),
        "PHerc0139-20260319133050": dict(
            url=HOST + "PHerc0139/volumes/20260319133050-2.403um-0.2m-77keV-masked.zarr/0",
            shape_zyx=[15137, 26061, 26061], pixel_um=2.403, exclude_z=None),
        "PHerc0139-20260319133554": dict(
            url=HOST + "PHerc0139/volumes/20260319133554-2.403um-0.2m-77keV-masked.zarr/0",
            shape_zyx=[19368, 26105, 26105], pixel_um=2.403, exclude_z=None),
        "PHerc0139-20260413113053": dict(
            url=HOST + "PHerc0139/volumes/20260413113053-1.129um-0.2m-59keV-masked.zarr/0",
            shape_zyx=[19297, 35971, 32318], pixel_um=1.129, exclude_z=None),
        "PHerc0139-20260930100252": dict(
            url=HOST + "PHerc0139/volumes/20260930100252-2.399um-0.2m-78keV-masked.zarr/0",
            shape_zyx=[76945, 26511, 26511], pixel_um=2.399, exclude_z=None),
        "PHerc0172-20241024131838": dict(
            url=HOST + "PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/0",
            shape_zyx=[21000, 6700, 9100], pixel_um=7.91, exclude_z=None),
        "PHerc0172-20241024131839": dict(
            url=HOST + "PHerc0172/volumes/20241024131839-7.910um-53keV-masked.zarr/0",
            shape_zyx=[20820, 6700, 9100], pixel_um=7.91, exclude_z=None),
        "PHerc0172-20261206143101": dict(
            url=HOST + "PHerc0172/volumes/20261206143101-7.910um-53keV-vctomo-pag80-masked.zarr/0",
            shape_zyx=[20820, 6700, 9100], pixel_um=7.91, exclude_z=None),
        "PHerc0175A": dict(
            url=HOST + "PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[12748, 9363, 9363], pixel_um=8.64, exclude_z=None),
        "PHerc0175B": dict(
            url=HOST + "PHerc0175B/volumes/20250521125822-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[15897, 9613, 9613], pixel_um=8.64, exclude_z=None),
        "PHerc0191": dict(
            url=HOST + "PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[18977, 8387, 8387], pixel_um=9.362, exclude_z=12651),
        "PHerc0211": dict(
            url=HOST + "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[19416, 7948, 7948], pixel_um=9.362, exclude_z=12944),
        "PHerc0257": dict(
            url=HOST + "PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[18872, 8388, 8388], pixel_um=9.362, exclude_z=12581),
        "PHerc0268": dict(
            url=HOST + "PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[14833, 12145, 12145], pixel_um=8.64, exclude_z=9888),
        "PHerc0306B": dict(
            url=HOST + "PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[15898, 8849, 8849], pixel_um=8.64, exclude_z=None),
        "PHerc0306B-20261202112005": dict(
            url=HOST + "PHerc0306B/volumes/20261202112005-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr/0",
            shape_zyx=[15898, 8849, 8849], pixel_um=8.64, exclude_z=None),
        "PHerc0343": dict(
            url=HOST + "PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[17998, 8595, 8595], pixel_um=8.64, exclude_z=None),
        "PHerc0343P-20250521134555": dict(
            url=HOST + "PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[5398, 5057, 5057], pixel_um=8.64, exclude_z=None),
        "PHerc0343P-20260304131111": dict(
            url=HOST + "PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0",
            shape_zyx=[20714, 13155, 13155], pixel_um=2.215, exclude_z=None),
        "PHerc0358": dict(
            url=HOST + "PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[14744, 7783, 7783], pixel_um=9.362, exclude_z=9829),
        "PHerc0483A": dict(
            url=HOST + "PHerc0483A/volumes/20250521140913-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[15898, 8849, 8849], pixel_um=8.64, exclude_z=None),
        "PHerc0483B": dict(
            url=HOST + "PHerc0483B/volumes/20251124083638-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[11880, 8343, 8343], pixel_um=8.64, exclude_z=None),
        "PHerc0490A": dict(
            url=HOST + "PHerc0490A/volumes/20250521151210-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[11698, 9101, 9101], pixel_um=8.64, exclude_z=None),
        "PHerc0490B": dict(
            url=HOST + "PHerc0490B/volumes/20250521151215-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[10648, 8343, 8343], pixel_um=8.64, exclude_z=None),
        "PHerc0500P2-20250526151718": dict(
            url=HOST + "PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr/0",
            shape_zyx=[28096, 18209, 18209], pixel_um=2.215, exclude_z=None),
        "PHerc0500P2-20250528085330": dict(
            url=HOST + "PHerc0500P2/volumes/20250528085330-4.317um-1.2m-111keV-masked.zarr/0",
            shape_zyx=[15838, 9423, 9423], pixel_um=4.317, exclude_z=None),
        "PHerc0500P2-20250820143440": dict(
            url=HOST + "PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[7057, 4196, 4196], pixel_um=9.362, exclude_z=None),
        "PHerc0500P2-20250821110041": dict(
            url=HOST + "PHerc0500P2/volumes/20250821110041-0.550um-0.1m-65keV-masked.zarr/0",
            shape_zyx=[12320, 10813, 3891], pixel_um=0.55, exclude_z=None),
        "PHerc0800": dict(
            url=HOST + "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[24298, 9867, 9867], pixel_um=8.64, exclude_z=16198),
        "PHerc0813": dict(
            url=HOST + "PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[16993, 7947, 7947], pixel_um=9.362, exclude_z=11328),
        "PHerc0814": dict(
            url=HOST + "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[19390, 5784, 5784], pixel_um=9.362, exclude_z=None),
        "PHerc0814-20260309142202": dict(
            url=HOST + "PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr/0",
            shape_zyx=[74568, 23891, 23891], pixel_um=2.399, exclude_z=None),
        "PHerc0814-20260521123630": dict(
            url=HOST + "PHerc0814/volumes/20260521123630-1.129um-0.2m-59keV-masked.zarr/0",
            shape_zyx=[46721, 22078, 20284], pixel_um=1.129, exclude_z=None),
        "PHerc0826": dict(
            url=HOST + "PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[16920, 8169, 8169], pixel_um=9.362, exclude_z=11280),
        "PHerc0841": dict(
            url=HOST + "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[19400, 7703, 7703], pixel_um=9.366, exclude_z=None),
        "PHerc0841-20260319124803": dict(
            url=HOST + "PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/0",
            shape_zyx=[15121, 30469, 30469], pixel_um=2.403, exclude_z=None),
        "PHerc0846A": dict(
            url=HOST + "PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[14019, 7726, 7726], pixel_um=9.362, exclude_z=None),
        "PHerc0846B": dict(
            url=HOST + "PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[13926, 7859, 7859], pixel_um=9.362, exclude_z=None),
        "PHerc1203": dict(
            url=HOST + "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[18977, 6844, 6844], pixel_um=9.362, exclude_z=12651),
        "PHerc1218": dict(
            url=HOST + "PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[23247, 7593, 7593], pixel_um=8.64, exclude_z=15498),
        "PHerc1447": dict(
            url=HOST + "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[24297, 8343, 8343], pixel_um=8.64, exclude_z=16198),
        "PHerc1451": dict(
            url=HOST + "PHerc1451/volumes/20250521151225-8.640um-1.2m-116keV-masked.zarr/0",
            shape_zyx=[17998, 5815, 5815], pixel_um=8.64, exclude_z=None),
        "PHerc1545": dict(
            url=HOST + "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0",
            shape_zyx=[20961, 7506, 7506], pixel_um=9.362, exclude_z=13974),
        "PHerc1667-20251217075048": dict(
            url=HOST + "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/0",
            shape_zyx=[37076, 15229, 15229], pixel_um=2.399, exclude_z=None),
        "PHerc1667-20260323082859": dict(
            url=HOST + "PHerc1667/volumes/20260323082859-1.129um-0.2m-59keV-masked.zarr/0",
            shape_zyx=[42209, 22122, 20276], pixel_um=1.129, exclude_z=None),
        "PHercParis4-20260411134726": dict(
            url=HOST + "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0",
            shape_zyx=[75784, 32693, 32693], pixel_um=2.4, exclude_z=None),
    }


BLOSC_ZSTD = frozenset(('PHerc0172-20241024131838', 'PHerc0172-20261206143101', 'PHerc0306B-20261202112005'))
