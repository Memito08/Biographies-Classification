from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


class BiographyCleaner:
    COMMON_ABBREVIATIONS = (
        r"M\.A\.",
        r"B\.A\.",
        r"B\.D\.",
        r"M\.B\.",
        r"M\.D\.",
        r"LL\.B\.",
        r"LL\.D\.",
        r"D\.D\.",
        r"Matric\..*?\.",
        r"Matric\..*?\..*?\.",
    )

    COMMON_TERMS = (
        "Scholar",
        "Fellow",
        r"Hon\.Fellow",
        "Exhibitioner",
        "Prizeman",
        r"FeU\.-Com",
    )

    def __init__(
        self,
        data_path: str | Path = "data/venn_readyfornow.csv",
        abbreviations_path: str | Path = "data/Abbreviations.txt",
    ) -> None:
        self.data_path = Path(data_path)
        self.abbreviations_path = Path(abbreviations_path)

    # I keep only the biography text that can still say something about career.
    def clean(self) -> pd.DataFrame:
        alumni = self._load_alumni()
        abbreviations = self._load_abbreviations()

        alumni["original"] = self._expand_abbreviations(
            alumni["original"],
            abbreviations,
        )
        alumni["career"] = alumni["original"].map(self._initial_clean)

        combined_pattern = "|".join(self.COMMON_ABBREVIATIONS + self.COMMON_TERMS)
        alumni = alumni[
            alumni["career"].str.contains(combined_pattern, regex=True, na=False)
        ].copy()

        for abbreviation in self.COMMON_ABBREVIATIONS:
            pattern = rf"^.*?\b{abbreviation}.*?(\.|;)"
            alumni["career"] = alumni["career"].str.replace(
                pattern, "", regex=True, n=1
            )

        for term in self.COMMON_TERMS:
            pattern = rf"^.*?\b{term},.*?(\.|;)"
            alumni["career"] = alumni["career"].str.replace(
                pattern, "", regex=True, n=1
            )

        alumni["career"] = (
            alumni["career"]
            .str.replace(r"\d", "", regex=True)
            .str.replace(r"^[\s\.,;\)]+", "", regex=True, n=1)
        )

        return alumni[alumni["career"] != ""].copy()

    # I save this once so the embedding step does not repeat the cleaning work.
    def save(self, output_path: str | Path) -> pd.DataFrame:
        cleaned = self.clean()
        cleaned.to_csv(output_path, index=False)
        return cleaned

    # The model only needs id, name, and text.
    def _load_alumni(self) -> pd.DataFrame:
        alumni = pd.read_csv(
            self.data_path,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            encoding="latin1",
        )
        return pd.DataFrame(
            {
                "id": alumni["patrickid"],
                "complete_name": alumni["last"] + ", " + alumni["first"],
                "original": alumni["original"],
            }
        )

    def _load_abbreviations(self) -> pd.DataFrame:
        abbreviations = pd.read_csv(
            self.abbreviations_path,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            encoding="latin1",
        )
        abbreviations["meaning"] = " " + abbreviations["meaning"] + " "
        return abbreviations

    # Replace known abbreviations before cutting the career text.
    @staticmethod
    def _expand_abbreviations(
        text_series: pd.Series,
        abbreviations: pd.DataFrame,
    ) -> pd.Series:
        meanings = dict(zip(abbreviations["abv"], abbreviations["meaning"]))
        abbreviation_pattern = "|".join(re.escape(abv) for abv in meanings)
        pattern = re.compile(rf"(^|\s)({abbreviation_pattern})($|,|\s)")

        def replace_match(match: re.Match[str]) -> str:
            return meanings[match[2]]

        return text_series.map(lambda text: pattern.sub(replace_match, text))

    # Death and marriage details often go after the career section, so no need to keep them
    @staticmethod
    def _initial_clean(text: str) -> str:
        career = text
        for pattern in (
            r"\bDied.*",
            r"\[.*?\]",
            r"\(.*?\)",
            r"\bMarried.*",
            r"\bLived.*",
        ):
            career = re.sub(pattern, "", career)
        return career


if __name__ == "__main__":
    BiographyCleaner().save("data/cleaned_biographies.csv")
