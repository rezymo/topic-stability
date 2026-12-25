# Reproduce

Use Python 3.11 or 3.12. The first run needs Internet access. Later runs reuse the scikit-learn cache in data/raw. The report refreshes in the project root.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py
~~~
