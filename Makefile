.PHONY: data run clean

data:
	py -3 src/download_data.py

run:
	py -3 src/recommend.py

clean:
	rm -rf __pycache__ src/__pycache__
