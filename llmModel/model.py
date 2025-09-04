# llmModel/model.py

from .processing.data_processing import DataProcessing
from .trainer.trainer import Trainer
from .evaluator.evaluator import Evaluator


class Model:
    def __init__(self,dataHandler):
        # print("Initializing Model...")

        # DataHandler URL does not need extra quotes
        self.data_handler = dataHandler

        # print("Loading and preprocessing data...")
        X_train, X_test, y_train, y_test = self.data_handler.load_and_preprocess()

        # Initialize data processing
        self.model = DataProcessing(X_train)

        # Train
        trainer = Trainer(self.model, learning_rate=0.1, epochs=25, batch_size=10)
        trainer.train(X_train, y_train)

        # Evaluate
        evaluator = Evaluator(self.model)
        evaluator.evaluate(X_test, y_test)
