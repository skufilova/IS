
using System;

namespace AIMLTGBot
{
    public class StudentNetwork
    {
        // ====================================================
        // 1. ПАРАМЕТРЫ НЕЙРОННОЙ СЕТИ
        // ====================================================

        // Количество нейронов в каждом слое.
        private readonly int inputCount;
        private readonly int hiddenCount;
        private readonly int outputCount;

        // Веса между входным и скрытым слоями.
        private readonly double[,] hiddenWeights;

        // Веса между скрытым и выходным слоями.
        private readonly double[,] outputWeights;

        // Смещения нейронов скрытого слоя.
        private readonly double[] hiddenBias;

        // Смещения нейронов выходного слоя.
        private readonly double[] outputBias;

        // Генератор случайных чисел.
        private readonly Random random = new Random(42);


        // ====================================================
        // 2. КОНСТРУКТОР НЕЙРОННОЙ СЕТИ
        // ====================================================

        public StudentNetwork(
            int inputCount,
            int hiddenCount,
            int outputCount)
        {
            this.inputCount = inputCount;
            this.hiddenCount = hiddenCount;
            this.outputCount = outputCount;

            // Создаем матрицы весов.
            hiddenWeights = new double[hiddenCount, inputCount];
            outputWeights = new double[outputCount, hiddenCount];

            // Создаем массивы смещений.
            // Начальные значения равны нулю.
            hiddenBias = new double[hiddenCount];
            outputBias = new double[outputCount];

            // Заполняем веса случайными значениями.
            InitializeWeights(hiddenWeights);
            InitializeWeights(outputWeights);
        }


        // ====================================================
        // 3. ИНИЦИАЛИЗАЦИЯ ВЕСОВ
        // ====================================================

        private void InitializeWeights(double[,] weights)
        {
            int rows = weights.GetLength(0);
            int columns = weights.GetLength(1);

            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < columns; j++)
                {
                    // Случайное значение от -0.4 до 0.4.
                    weights[i, j] =
                        (random.NextDouble() - 0.5) * 0.8;
                }
            }
        }


        // ====================================================
        // 4. ФУНКЦИЯ АКТИВАЦИИ
        // ====================================================

        // Сигмоида переводит входное значение
        // в диапазон от 0 до 1.
        private static double Sigmoid(double value)
        {
            return 1.0 / (1.0 + Math.Exp(-value));
        }

        // Производная сигмоиды.
        // Используется при обратном распространении ошибки.
        private static double SigmoidDerivative(double value)
        {
            return value * (1.0 - value);
        }


        // ====================================================
        // 5. ВЫЧИСЛЕНИЕ ЗНАЧЕНИЙ ОДНОГО СЛОЯ
        // ====================================================

        private static double[] CalculateLayer(
            double[,] weights,
            double[] bias,
            double[] inputs)
        {
            // Количество нейронов текущего слоя.
            int neuronCount = bias.Length;

            // Результаты работы нейронов.
            double[] outputs = new double[neuronCount];

            // Перебираем нейроны текущего слоя.
            for (int i = 0; i < neuronCount; i++)
            {
                // Начинаем со смещения нейрона.
                double sum = bias[i];

                // Вычисляем взвешенную сумму входов.
                for (int j = 0; j < inputs.Length; j++)
                {
                    sum += weights[i, j] * inputs[j];
                }

                // Применяем функцию активации.
                outputs[i] = Sigmoid(sum);
            }

            return outputs;
        }


        // ====================================================
        // 6. ПРЯМОЕ РАСПРОСТРАНЕНИЕ СИГНАЛА
        // ====================================================

        public double[] Compute(double[] inputs)
        {
            // Вычисляем значения скрытого слоя.
            double[] hiddenOutputs = CalculateLayer(
                hiddenWeights,
                hiddenBias,
                inputs
            );

            // Вычисляем значения выходного слоя.
            double[] outputs = CalculateLayer(
                outputWeights,
                outputBias,
                hiddenOutputs
            );

            return outputs;
        }


        // ====================================================
        // 7. ОБУЧЕНИЕ НЕЙРОННОЙ СЕТИ
        // ====================================================

        public double Learn(
            double[] inputs,
            double[] target,
            double learningRate)
        {
            // ------------------------------------------------
            // Этап 1. Прямое распространение сигнала.
            // ------------------------------------------------

            double[] hiddenOutputs = CalculateLayer(
                hiddenWeights,
                hiddenBias,
                inputs
            );

            double[] outputs = CalculateLayer(
                outputWeights,
                outputBias,
                hiddenOutputs
            );


            // ------------------------------------------------
            // Этап 2. Вычисление ошибки выходного слоя.
            // ------------------------------------------------

            double[] outputErrors = CalculateOutputErrors(
                outputs,
                target
            );


            // ------------------------------------------------
            // Этап 3. Распространение ошибки
            // на скрытый слой.
            // ------------------------------------------------

            double[] hiddenErrors = CalculateHiddenErrors(
                hiddenOutputs,
                outputErrors
            );


            // ------------------------------------------------
            // Этап 4. Обновление весов выходного слоя.
            // ------------------------------------------------

            UpdateOutputWeights(
                hiddenOutputs,
                outputErrors,
                learningRate
            );


            // ------------------------------------------------
            // Этап 5. Обновление весов скрытого слоя.
            // ------------------------------------------------

            UpdateHiddenWeights(
                inputs,
                hiddenErrors,
                learningRate
            );


            // ------------------------------------------------
            // Этап 6. Расчет среднеквадратичной ошибки.
            // ------------------------------------------------

            double error = CalculateMeanSquaredError(
                outputs,
                target
            );

            return error;
        }


        // ====================================================
        // 8. ОШИБКИ ВЫХОДНОГО СЛОЯ
        // ====================================================

        private double[] CalculateOutputErrors(
            double[] outputs,
            double[] target)
        {
            double[] errors = new double[outputCount];

            for (int i = 0; i < outputCount; i++)
            {
                // Разница между правильным ответом
                // и фактическим выходом нейросети.
                double difference = target[i] - outputs[i];

                // Учитываем производную функции активации.
                errors[i] =
                    difference *
                    SigmoidDerivative(outputs[i]);
            }

            return errors;
        }


        // ====================================================
        // 9. ОШИБКИ СКРЫТОГО СЛОЯ
        // ====================================================

        private double[] CalculateHiddenErrors(
            double[] hiddenOutputs,
            double[] outputErrors)
        {
            double[] errors = new double[hiddenCount];

            // Перебираем нейроны скрытого слоя.
            for (int j = 0; j < hiddenCount; j++)
            {
                double sum = 0;

                // Вычисляем вклад текущего скрытого нейрона
                // в ошибки всех выходных нейронов.
                for (int i = 0; i < outputCount; i++)
                {
                    sum +=
                        outputWeights[i, j] *
                        outputErrors[i];
                }

                // Учитываем производную сигмоиды.
                errors[j] =
                    sum *
                    SigmoidDerivative(hiddenOutputs[j]);
            }

            return errors;
        }


        // ====================================================
        // 10. ОБНОВЛЕНИЕ ВЕСОВ ВЫХОДНОГО СЛОЯ
        // ====================================================

        private void UpdateOutputWeights(
            double[] hiddenOutputs,
            double[] outputErrors,
            double learningRate)
        {
            // Перебираем выходные нейроны.
            for (int i = 0; i < outputCount; i++)
            {
                // Корректируем смещение нейрона.
                outputBias[i] +=
                    learningRate * outputErrors[i];

                // Корректируем веса связей со скрытым слоем.
                for (int j = 0; j < hiddenCount; j++)
                {
                    double correction =
                        learningRate *
                        outputErrors[i] *
                        hiddenOutputs[j];

                    outputWeights[i, j] += correction;
                }
            }
        }


        // ====================================================
        // 11. ОБНОВЛЕНИЕ ВЕСОВ СКРЫТОГО СЛОЯ
        // ====================================================

        private void UpdateHiddenWeights(
            double[] inputs,
            double[] hiddenErrors,
            double learningRate)
        {
            // Перебираем скрытые нейроны.
            for (int i = 0; i < hiddenCount; i++)
            {
                // Корректируем смещение нейрона.
                hiddenBias[i] +=
                    learningRate * hiddenErrors[i];

                // Корректируем веса связей с входным слоем.
                for (int j = 0; j < inputCount; j++)
                {
                    double correction =
                        learningRate *
                        hiddenErrors[i] *
                        inputs[j];

                    hiddenWeights[i, j] += correction;
                }
            }
        }


        // ====================================================
        // 12. РАСЧЕТ СРЕДНЕКВАДРАТИЧНОЙ ОШИБКИ
        // ====================================================

        private static double CalculateMeanSquaredError(
            double[] outputs,
            double[] target)
        {
            double sum = 0;

            for (int i = 0; i < outputs.Length; i++)
            {
                double difference = outputs[i] - target[i];

                sum += difference * difference;
            }

            // Среднее значение квадратов ошибок.
            return sum / outputs.Length;
        }
    }
}
