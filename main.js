 // --- DATOS REQUERIDOS ---
        const dataX = [-6, -5, -4, -3, -2, -1, 0, 1, 2];
        const dataY = [-6, -4, -2, 0, 2, 4, 6, 8, 10];
        const numSamples = dataX.length;
        const totalEpochs = 350;

        // --- DOM ---
        const statusBox = document.getElementById('statusBox');
        const inputX = document.getElementById('inputX');
        const btnPredict = document.getElementById('btnPredict');
        const resultado = document.getElementById('resultado');

        // --- GRÁFICA (Chart.js) COMPACTA ---
        const epochValues = [];
        const lossValues = [];
        const ctx = document.getElementById('lossChart').getContext('2d');
        
        const lossChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: epochValues,
                datasets: [{
                    label: 'Error',
                    data: lossValues,
                    borderColor: '#2ecc71', // Verde esmeralda brillante
                    backgroundColor: 'rgba(46, 204, 113, 0.08)',
                    borderWidth: 3,
                    pointRadius: 0, 
                    fill: true,
                    tension: 0.2
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                elements: { line: { tension: 0 } }, // Curva más suave
                scales: {
                    x: { title: { display: true, text: 'Época' }, ticks: { maxTicksLimit: 12, autoSkip: true } },
                    y: { title: { display: true, text: 'Error' }, beginAtZero: true }
                }
            }
        });

        let modelo;

        // --- TENSORFLOW.JS ---
        async function iniciarTodo() {
            // Asegurarse de que la gráfica sea visible antes de entrenar
            lossChart.update();

            const xsTrain = tf.tensor2d(dataX, [numSamples, 1]);
            const ysTrain = tf.tensor2d(dataY, [numSamples, 1]);

            modelo = tf.sequential();
            modelo.add(tf.layers.dense({units: 1, inputShape: [1]}));
            
            modelo.compile({
                loss: 'meanSquaredError', 
                optimizer: tf.train.adam(0.005)
            });

            await modelo.fit(xsTrain, ysTrain, {
                epochs: totalEpochs,
                callbacks: {
                    onEpochEnd: (epoch, logs) => {
                        const currentEpoch = epoch + 1;
                        
                        epochValues.push(currentEpoch);
                        lossValues.push(logs.loss);
                        lossChart.update();

                        statusBox.innerText = `⏳ Épocas: ${currentEpoch} / ${totalEpochs}`;
                    }
                }
            });

            statusBox.className = "status ready";
            statusBox.innerText = "✅ Modelo Listo";
            
            inputX.disabled = false;
            btnPredict.disabled = false;

            xsTrain.dispose();
            ysTrain.dispose();
        }

        // --- PREDICCIÓN ---
        btnPredict.addEventListener('click', () => {
            const valX = parseFloat(inputX.value);
            
            if (isNaN(valX)) {
                resultado.innerText = "❌ Ingrese un número.";
                return;
            }

            tf.tidy(() => {
                const inputTensor = tf.tensor2d([valX], [1, 1]);
                const prediccion = modelo.predict(inputTensor);
                const valY = prediccion.dataSync()[0];

                resultado.innerHTML = `<strong>Y = ${valY.toFixed(1)}</strong>`;
            });
        });

        // Arrancar automáticamente
        iniciarTodo();