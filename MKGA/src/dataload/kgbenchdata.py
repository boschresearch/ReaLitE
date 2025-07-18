# This source code is from MKGA (w/ slight adaptations)
#   (https://gitlab.com/patryk.preisner/mkga/-/blob/main/src/dataload/kgbenchdata.py)
# Copyright (c) 2023 Patryk Preisner
# This source code is licensed under the Apache license found in the
# 3rd-party-licenses.txt file in the root directory of this source tree.

from datetime import datetime
from torch import vstack
import kgbench as kg
import os
import pickle
import re

from utils import Data
from utils import (
    get_relevant_relations,
    RDF_DECIMAL_TYPES,
    ensure_data_symmetry,
    RDF_NUMBER_TYPES,
    RDF_DATE_TYPES,
    IMAGE_TYPES,
    POTENTIAL_TEXT_TYPES,
)

BASE_FILE_PATH = "data/raw"


def amplus(final=True, torch=True, prune_dist=None, **kwargs) -> Data:
    """
    Load the Amplus dataset.

    Args:
        final (bool): Flag indicating whether to use the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.
        **kwargs: Additional keyword arguments.

    Returns:
        Data: The loaded Amplus dataset.

    """
    if _pickle_exist(
        "amplus", final=final, torch=torch, prune_dist=prune_dist
    ):
        data = _load_pickle(
            "amplus", final=final, torch=torch, prune_dist=prune_dist
        )
    else:
        pickle_name = f'amplus_{"final" if final else ""}_{"torch" if torch else ""}_{prune_dist}'
        data = _load("amplus", final=final, torch=torch, prune_dist=prune_dist)
        print("clean up data (transform decimals)")
        if (
            data != None
            and data.triples != None
            and data.i2e != None
            and data.e2i != None
        ):
            # clean up decimal values for further discretization processes, given bad data quality.
            relevant_relations = get_relevant_relations(
                data, RDF_DECIMAL_TYPES
            )
            for relation in relevant_relations:
                for triple in data.triples[data.triples[:, 1] == relation]:
                    regex_search = re.search(
                        r"[0-9]+\.?[0-9]*", data.i2e[triple[2]][0]
                    )
                    new_string = "0"
                    if regex_search != None:
                        new_string = regex_search.group()  # get first result
                    data.e2i.pop(data.i2e[triple[2]])
                    data.i2e[triple[2]] = (new_string, data.i2e[triple[2]][1])
                    data.e2i[data.i2e[triple[2]]] = int(triple[2])
            data = ensure_data_symmetry(data)
        print("save file...")
        with open(f"{BASE_FILE_PATH}/{pickle_name}.pickle", "wb") as f:
            pickle.dump(data, f)
    return data


def amplus_numbers_and_dates_separate(
    final=True, torch=True, prune_dist=None, **kwargs
) -> Data:
    """
    Load the Amplus dataset.

    Args:
        final (bool): Flag indicating whether to use the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.
        **kwargs: Additional keyword arguments.

    Returns:
        Data: The loaded Amplus dataset.

    """
    if _pickle_exist(
        "amplus_numbers_and_dates_separate",
        final=final,
        torch=torch,
        prune_dist=prune_dist,
    ):
        data = _load_pickle(
            "amplus_numbers_and_dates_separate",
            final=final,
            torch=torch,
            prune_dist=prune_dist,
        )
    else:
        pickle_name = f'amplus_numbers_and_dates_separate_{"final" if final else ""}_{"torch" if torch else ""}_{prune_dist}'
        data = _load(
            "amplus",
            final=final,
            torch=torch,
            prune_dist=prune_dist,
            create_inverse_triples=False,
        )
        print("clean up data (transform decimals)")
        if (
            data != None
            and data.triples != None
            and data.i2e != None
            and data.e2i != None
        ):
            # clean up decimal values for further discretization processes, given bad data quality.
            relevant_relations = get_relevant_relations(
                data, RDF_DECIMAL_TYPES
            )
            for relation in relevant_relations:
                for triple in data.triples[data.triples[:, 1] == relation]:
                    regex_search = re.search(
                        r"[0-9]+\.?[0-9]*", data.i2e[triple[2]][0]
                    )
                    new_string = "0"
                    if regex_search != None:
                        new_string = regex_search.group()  # get first result
                    data.e2i.pop(data.i2e[triple[2]])
                    data.i2e[triple[2]] = (new_string, data.i2e[triple[2]][1])
                    data.e2i[data.i2e[triple[2]]] = int(triple[2])
            # data = ensure_data_symmetry(data)

            separate_numeric_triples(
                data, date_format="%Y-%m-%d"  # format: 1840-01-01
            )
            remove_image_and_text_triples(data)

        print("save file...")
        with open(f"{BASE_FILE_PATH}/{pickle_name}.pickle", "wb") as f:
            pickle.dump(data, f)
    return data


def dmgfull(final=True, torch=True, prune_dist=None, **kwargs) -> Data:
    """
    Load the dmgfull dataset.

    Args:
        final (bool): Flag indicating whether to use the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.
        **kwargs: Additional keyword arguments.

    Returns:
        Data: The loaded dmgfull dataset.

    """
    if _pickle_exist(
        "dmgfull", final=final, torch=torch, prune_dist=prune_dist
    ):
        data = _load_pickle(
            "dmgfull", final=final, torch=torch, prune_dist=prune_dist
        )
    else:
        pickle_name = f'dmgfull_{"final" if final else ""}_{"torch" if torch else ""}_{prune_dist}'
        data = _load(
            "dmgfull", final=final, torch=torch, prune_dist=prune_dist
        )
        print("save file...")
        with open(f"{BASE_FILE_PATH}/{pickle_name}.pickle", "wb") as f:
            pickle.dump(data, f)
    return data


def dmgfull_numbers_and_dates_separate(
    final=True, torch=True, prune_dist=None, **kwargs
) -> Data:
    """
    Load the dmgfull dataset.

    Args:
        final (bool): Flag indicating whether to use the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.
        **kwargs: Additional keyword arguments.

    Returns:
        Data: The loaded dmgfull dataset.

    """
    if _pickle_exist(
        "dmgfull_numbers_and_dates_separate",
        final=final,
        torch=torch,
        prune_dist=prune_dist,
    ):
        data = _load_pickle(
            "dmgfull_numbers_and_dates_separate",
            final=final,
            torch=torch,
            prune_dist=prune_dist,
        )
    else:
        pickle_name = f'dmgfull_numbers_and_dates_separate_{"final" if final else ""}_{"torch" if torch else ""}_{prune_dist}'
        data = _load(
            "dmgfull",
            final=final,
            torch=torch,
            prune_dist=prune_dist,
            create_inverse_triples=False,
        )
        if (
            data != None
            and data.triples != None
            and data.i2e != None
            and data.e2i != None
        ):
            separate_numeric_triples(data)
            remove_image_and_text_triples(data)

        print("save file...")
        with open(f"{BASE_FILE_PATH}/{pickle_name}.pickle", "wb") as f:
            pickle.dump(data, f)
    return data


def dmg777k(final=True, torch=True, prune_dist=None, **kwargs) -> Data:
    """
    Load the dmg777k dataset.

    Args:
        final (bool): Flag indicating whether to use the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.
        **kwargs: Additional keyword arguments.

    Returns:
        Data: The loaded dmg777k dataset.

    """
    if _pickle_exist(
        "dmg777k", final=final, torch=torch, prune_dist=prune_dist
    ):
        data = _load_pickle(
            "dmg777k", final=final, torch=torch, prune_dist=prune_dist
        )
    else:
        pickle_name = f'dmg777k_{"final" if final else ""}_{"torch" if torch else ""}_{prune_dist}'
        data = _load(
            "dmg777k", final=final, torch=torch, prune_dist=prune_dist
        )
        print("save file...")
        with open(f"{BASE_FILE_PATH}/{pickle_name}.pickle", "wb") as f:
            pickle.dump(data, f)
    return data


def dmg777k_numbers_and_dates_separate(
    final=True,
    torch=True,
    prune_dist=None,
    **kwargs,
) -> Data:
    """
    Load the dmg777k dataset.

    Args:
        final (bool): Flag indicating whether to use the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.
        **kwargs: Additional keyword arguments.

    Returns:
        Data: The loaded dmg777k dataset.

    """
    if _pickle_exist(
        "dmg777k_numbers_and_dates_separate",
        final=final,
        torch=torch,
        prune_dist=prune_dist,
    ):
        data = _load_pickle(
            "dmg777k_numbers_and_dates_separate",
            final=final,
            torch=torch,
            prune_dist=prune_dist,
        )
    else:
        pickle_name = f'dmg777k_numbers_and_dates_separate_{"final" if final else ""}_{"torch" if torch else ""}_{prune_dist}'
        data = _load(
            "dmg777k",
            final=final,
            torch=torch,
            prune_dist=prune_dist,
            create_inverse_triples=False,  # inverse triples will be handled by PyKEEN when loading the dataset there
        )
        data.name = "dmg777k_numbers_and_dates_separate"

        if (
            data != None
            and data.triples != None
            and data.i2e != None
            and data.e2i != None
        ):
            separate_numeric_triples(data)
            remove_image_and_text_triples(data)

        print("save file...")
        with open(f"{BASE_FILE_PATH}/{pickle_name}.pickle", "wb") as f:
            pickle.dump(data, f)

    return data


def mdgenre(final=True, torch=True, prune_dist=None, **kwargs) -> Data:
    """
    Load the mdgenre dataset.

    Args:
        final (bool): Flag indicating whether to use the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.
        **kwargs: Additional keyword arguments.

    Returns:
        Data: The loaded mdgenre dataset.

    """
    if _pickle_exist(
        "mdgenre", final=final, torch=torch, prune_dist=prune_dist
    ):
        data = _load_pickle(
            "mdgenre", final=final, torch=torch, prune_dist=prune_dist
        )
    else:
        pickle_name = f'mdgenre_{"final" if final else ""}_{"torch" if torch else ""}_{prune_dist}'
        data = _load(
            "mdgenre", final=final, torch=torch, prune_dist=prune_dist
        )
        print("save file...")
        with open(f"{BASE_FILE_PATH}/{pickle_name}.pickle", "wb") as f:
            pickle.dump(data, f)
    return data


def mdgenre_numbers_and_dates_separate(
    final=True, torch=True, prune_dist=None, **kwargs
) -> Data:
    """
    Load the mdgenre dataset.

    Args:
        final (bool): Flag indicating whether to use the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.
        **kwargs: Additional keyword arguments.

    Returns:
        Data: The loaded mdgenre dataset.

    """
    if _pickle_exist(
        "mdgenre_numbers_and_dates_separate",
        final=final,
        torch=torch,
        prune_dist=prune_dist,
    ):
        data = _load_pickle(
            "mdgenre_numbers_and_dates_separate",
            final=final,
            torch=torch,
            prune_dist=prune_dist,
        )
    else:
        pickle_name = f'mdgenre_numbers_and_dates_separate{"final" if final else ""}_{"torch" if torch else ""}_{prune_dist}'
        data = _load(
            "mdgenre",
            final=final,
            torch=torch,
            prune_dist=prune_dist,
            create_inverse_triples=False,
        )
        if (
            data != None
            and data.triples != None
            and data.i2e != None
            and data.e2i != None
        ):
            separate_numeric_triples(
                data, date_format="%Y-%m-%dT%H:%M:%S%z"
            )  # format: 1969-10-08T00:00:00+00:00
            remove_image_and_text_triples(data)

        print("save file...")
        with open(f"{BASE_FILE_PATH}/{pickle_name}.pickle", "wb") as f:
            pickle.dump(data, f)
    return data


def _filter_tensor_by_col(triples, filter_values, col_index, keep=True):
    if keep:
        return vstack(
            [
                triple
                for triple in triples
                if triple[col_index] in filter_values
            ]
        )
    else:
        return vstack(
            [
                triple
                for triple in triples
                if triple[col_index] not in filter_values
            ]
        )


def _date_to_float(date_s, format="%Y-%m-%dT%H:%M:%S%z"):
    try:
        date = datetime.strptime(date_s, format).date()
    except ValueError as e:
        print(f"{e}")
        return 0

    month_padded = "{:02d}".format(date.month)
    day_padded = "{:02d}".format(date.day)
    return float(f"{date.year}.{month_padded}{day_padded}")


def separate_numeric_triples(data: Data, date_format="%Y-%m-%dT%H:%M:%S%z"):
    print(
        "Extract numeric literals as triples to a separate variable of Data object"
    )

    numeric_relations = get_relevant_relations(data, RDF_NUMBER_TYPES)
    date_relations = get_relevant_relations(data, RDF_DATE_TYPES)
    literal_relations = numeric_relations + date_relations

    data.numeric_triples = _filter_tensor_by_col(
        data.triples, literal_relations, 1
    )
    print(
        f"Found {data.numeric_triples.shape[0]} triples that contain a date or a number"
    )

    if len(date_relations) > 0:
        date_triples = _filter_tensor_by_col(data.triples, date_relations, 1)
        print(f"Found {date_triples.shape[0]} triples that contain a date")

        dates_i2e = {triple[2]: data.i2e[triple[2]] for triple in date_triples}
        dates_to_numbers_i2e = {
            i: (_date_to_float(e[0], date_format), e[1])
            for i, e in dates_i2e.items()
        }

        invalid_date_ids = []
        for i, e in dates_to_numbers_i2e.items():
            if e[0] == 0:  # date that failed during date-to-float conversion
                invalid_date_ids.append(i)
                continue

            data.i2e[i] = e

        print(
            f"Found {len(invalid_date_ids)} invalid date values that could not be converted using format: {date_format}\nRemoving these triples..."
        )
        data.numeric_triples = _filter_tensor_by_col(
            data.numeric_triples, invalid_date_ids, 2, keep=False
        )

    data.triples = _filter_tensor_by_col(
        data.triples, literal_relations, 1, keep=False
    )


def remove_image_and_text_triples(data: Data):
    print("Remove image and text triples")

    image_and_text_relations = get_relevant_relations(
        data, IMAGE_TYPES + POTENTIAL_TEXT_TYPES
    )

    data.triples = _filter_tensor_by_col(
        data.triples, image_and_text_relations, 1, keep=False
    )
    print(
        f"{data.triples.shape[0]} triples left after removing image and text triples"
    )


def _load(
    dataset_name="dmg777k",
    final=True,
    torch=True,
    prune_dist=None,
    create_inverse_triples=True,
    **kwargs,
) -> Data:
    """
    Base load method,
    used to load any kgbench dataset and transforming into a "not None" variant of the dataset.

    Args:
        dataset_name (str): kgbench dataset name. possible: ['amplus', 'dblp', 'dmgfull', 'dmg777k', 'mdgenre']
        final (str): kgbench dataset name. possible: ['amplus', 'dblp', 'dmgfull', 'dmg777k', 'mdgenre']
    Returns:
        Data: KG, encoded using kgbench Dataset object

    Args:
        dataset_name (str): Name of kgbench dataset name.
        possible: ['amplus', 'dblp', 'dmgfull', 'dmg777k', 'mdgenre']. Defaults to "dmg777k".
        final (bool): Flag indicating whether to load the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.
        **kwargs: Additional keyword arguments.

    Returns:
        Data: The loaded dataset.

    """

    # ignore warning, datatype loaded here is extended by datatypes defined in the framework specific Data type
    data: Data = kg.load(dataset_name, final, torch, prune_dist=prune_dist)  # type: ignore

    # fixing https://github.com/pbloem/kgbench-loader/issues/2 for unpruned datasets
    if prune_dist == None:
        clean_e2i = {}
        for e in data.e2i.keys():
            clean_e2i[e[1]] = e[0]
        data.e2i = clean_e2i

    if create_inverse_triples:
        print("ensure data symmetry...")
        data = ensure_data_symmetry(data)

    return data


def _pickle_exist(
    dataset_name="dmg777k", final=True, torch=True, prune_dist=None
) -> bool:
    """
    Check if pickled version of dataset exists.

    Args:
        dataset_name (str): Name of the dataset. Defaults to "dmg777k".
        final (bool): Flag indicating whether to load the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.
    Returns:
        bool: True if the pickled dataset exists, False otherwise.

    """
    pickle_name = f'{dataset_name}_{"final" if final else ""}_{"torch" if torch else ""}_{prune_dist}'
    return os.path.exists(f"{BASE_FILE_PATH}/{pickle_name}.pickle")


def _load_pickle(
    dataset_name="dmg777k", final=True, torch=True, prune_dist=None
) -> Data:
    """
    Load the dataset from a pickled file.

    Args:
        dataset_name (str): Name of the dataset to load. Defaults to "dmg777k".
        final (bool): Flag indicating whether to load the final version of the dataset. Defaults to True.
        torch (bool): Flag indicating whether to convert the dataset to Torch tensors. Defaults to True.
        prune_dist (float): Distance threshold for pruning. Defaults to None.

    Returns:
        Data: The loaded dataset.

    """
    pickle_name = f'{dataset_name}_{"final" if final else ""}_{"torch" if torch else ""}_{prune_dist}'
    with open(f"{BASE_FILE_PATH}/{pickle_name}.pickle", "rb") as f:
        data: Data = pickle.load(f)
    return data
