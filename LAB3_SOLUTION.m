

% x = 0.1: 1/22: 1 is interpreted as 20 points from 0.1 to 1.
N = 20;
x = linspace(0.1, 1, N)'; % Generate 20 points equally spaced between 0.1 and 1

% 1.2 Desired Output Data Calculation
y_desired = (1 + 0.6 * sin(2 * pi * x / 0.7) + 0.3 * sin(2 * pi * x)) / 2;

% 1.3 Manually Selected RBF Parameters
c1 = 0.2; % Center of RBF 1
r1 = 0.2; % Radius (Standard Deviation) of RBF 1
c2 = 0.9; % Center of RBF 2
r2 = 0.2; % Radius (Standard Deviation) of RBF 2



% Learning Parameters
eta = 0.01;      % Learning Rate (eta)
epochs = 1000;   % Number of training epochs

W = zeros(3, 1); 

disp('Starting RBF Network Training...');
Error_History = zeros(epochs, 1);

for epoch = 1:epochs
    
    Total_Squared_Error = 0;
    
    % Loop through all 20 examples (sequential processing)
    for k = 1:N 
        
        % Current Input and Desired Output
        x_k = x(k);
        y_k = y_desired(k);
        
         F1 = exp(-(x_k - c1)^2 / (2 * r1^2));
        F2 = exp(-(x_k - c2)^2 / (2 * r2^2));
        
        % The feature vector Phi = [Bias term (1), F1, F2]'
        Phi_k = [1; F1; F2]; 
        
        % b. Calculate Predicted Output
        y_hat_k = W' * Phi_k; % W' * Phi_k = w0*1 + w1*F1 + w2*F2
        
        % c. Calculate Error
        error_k = y_k - y_hat_k;
        
        % d. Update Weights (Delta Rule / LMS)
        % W(t+1) = W(t) + eta * error_k * Phi_k
        W = W + eta * error_k * Phi_k;
        
        Total_Squared_Error = Total_Squared_Error + error_k^2;
    end
    
    % Store the Mean Squared Error for the epoch
    Error_History(epoch) = Total_Squared_Error / N; 
end

% --- 4. Results and Visualization ---

disp('Training Finished.');
fprintf('\nFinal Estimated Output Layer Parameters:\n');
fprintf('  w0 (Bias): %.4f\n', W(1));
fprintf('  w1 (Weight for F1): %.4f\n', W(2));
fprintf('  w2 (Weight for F2): %.4f\n', W(3));
fprintf('  Final MSE: %.6f\n', Error_History(end));

% Test the trained network over a dense range
x_test = linspace(0.1, 1, 100)'; 
F1_test = exp(-(x_test - c1).^2 / (2 * r1^2));
F2_test = exp(-(x_test - c2).^2 / (2 * r2^2));

% Predicted output for test data
y_predicted_test = W(1) + W(2) * F1_test + W(3) * F2_test;

% Plotting the results
figure;
subplot(2, 1, 1);
plot(x, y_desired, 'ko', 'MarkerFaceColor', 'k', 'DisplayName', 'Desired Output (Training Data)');
hold on;
plot(x_test, y_predicted_test, 'r-', 'LineWidth', 2, 'DisplayName', 'RBF Network Approximation');
title('RBF Network Approximation');
xlabel('Input (x)');
ylabel('Output (y)');
legend('Location', 'best');
grid on;

subplot(2, 1, 2);
plot(1:epochs, Error_History, 'b-');
title('Mean Squared Error (MSE) vs. Epoch');
xlabel('Epoch');
ylabel('MSE');
grid on;