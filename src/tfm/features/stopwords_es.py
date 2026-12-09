"""Palabras vacías (español + inglés) sin acentos, coherentes con strip_accents='unicode'."""
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_ES = """
a al algo algun alguna algunas alguno algunos ante antes aqui asi aun aunque bien cada casi como con contra
cual cuando cuanto de del desde donde dos el ella ellas ello ellos en entre era eran es esa esas ese eso esos
esta estaba estaban estado estamos estan estar estas este esto estos estoy fue fueron fui ha haber habia han
hasta hay hace hacer he la las le les lo los mas me mi mis mucho muchos muy nada ni no nos nosotros nuestra
nuestro o os otra otras otro otros para pero poco por porque puede pueden que quien quienes se sea segun ser si
sido sin sobre solo son su sus tambien tan tanto te tiene tienen todo todos tras tu tus un una unas uno unos
usted va vamos van varios vez vimos visita voy vosotros ya yo
muy bien buen buena bueno gran grande tiene tener tienes fue estuvimos estuve fuimos ver vimos vi visto
""".split()


def _strip(w: str) -> str:
    """Elimina los acentos de una palabra para igualarla a los textos normalizados."""
    return "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")


STOPWORDS = sorted({_strip(w) for w in _ES} | set(ENGLISH_STOP_WORDS))
