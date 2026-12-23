% start_state_v2.m  -  start state with the fine detail kept in R_start (no training)
% Change from start_state.m: (1) F is multiplied by a noise-gated detail ratio D, so L0's
% texture goes into R_start and L_start stays smooth; (2) pure black pixels get their colour
% from neighbours (no black specks). R_start .* L_start still equals I.

low_path = '1.png';                                % dark input image
gt_path  = '<path to the matching reference image>';  % only used for the final comparison
k_tau    = 2;                                      % noise gate: details smaller than k_tau * sigma are treated as noise (my starting guess; try 1, 2, 3)

I  = im2double(imread(low_path));                  % read the dark RGB image, values scaled to [0,1]
eps_div = 1e-4;                                    % small floor so we never divide by zero

L0 = max(I, [], 3);                                % L0 = max of R,G,B at every pixel

mask  = [1 -2 1; -2 4 -2; 1 -2 1];                 % Immerkaer 3x3 mask: ignores smooth content, keeps noise
resp  = conv2(L0, mask, 'valid');                  % mask response over L0 (no border pixels)
sigma = mean(abs(resp(:))) * sqrt(pi/2) / 6;       % noise standard deviation of L0: one number for the image

sigma_r = max(4 * sigma, 1e-4);                    % bilateral range width = 4 x noise
r = 4;  sigma_s = 2;                               % bilateral window radius and spatial width (pixels)
Lp = padarray(L0, [r r], 'replicate');             % pad borders by repeating edge pixels
[h, w] = size(L0);                                 % image height and width
num = zeros(h, w);  den = zeros(h, w);             % running sums of weighted values and of weights
for dy = -r:r                                      % loop over vertical offsets in the window
    for dx = -r:r                                  % loop over horizontal offsets in the window
        nb  = Lp(r+1+dy : r+dy+h, r+1+dx : r+dx+w);                                       % neighbour value at offset (dy,dx)
        wgt = exp(-(dx^2 + dy^2) / (2*sigma_s^2)) .* exp(-(nb - L0).^2 / (2*sigma_r^2));  % space weight x similarity weight
        num = num + wgt .* nb;                     % add weighted neighbour
        den = den + wgt;                           % add weight
    end
end
Ls = num ./ den;                                   % Ls = smoothed L0 (this is B: edges kept, noise reduced)

m   = max(mean(L0(:)), eps_div);                   % mean brightness of L0
psi = 10 + (1 - m) / m;                            % darker image gives larger psi, so stronger brightening
F   = (2/pi) * atan(psi * Ls);                     % brightness target F (same as before)

d  = L0 - Ls;                                      % residual: noise + fine texture that the smoothing removed
dg = sign(d) .* max(abs(d) - k_tau*sigma, 0);      % soft threshold: noise-sized part of d becomes 0, larger part is kept
D  = 1 + dg ./ max(Ls, 4*sigma);                   % relative detail ratio (about L0/Ls); floor 4*sigma stops large boosts in very dark areas; D > 0

R0 = I ./ max(L0, eps_div);                        % R0 = colour only (largest channel is 1); wrong (0) at pure black pixels
valid = L0 >= eps_div;                             % pixels whose colour is known (not pure black)
R0f = R0;                                          % copy of R0 in which black pixels get a filled colour
for c = 1:3                                        % do each colour channel
    Rc   = R0(:,:,c);                              % this channel of R0
    fill = imgaussfilt(Rc .* valid, 2) ./ max(imgaussfilt(double(valid), 2), 1e-3);   % average of the known colours nearby
    Rc(~valid) = fill(~valid);                     % use that average only at black pixels (stops black specks)
    R0f(:,:,c) = Rc;                               % store back
end
R_start = min(max(R0f .* F .* D, 0), 1);           % brightened image with detail: largest channel is F*D, not the smooth F
L_start = min(max(L0 ./ max(F .* D, eps_div), 0), 1);   % L_start = L0 / (F*D): now smooth, so R_start .* L_start = I still holds

R_old = min(max(R0 .* F, 0), 1);                   % old start state (no detail), kept only for the comparison below
gt    = im2double(imread(gt_path));                % reference image, used only for measuring
hp = @(X) mean2(abs(X - imgaussfilt(X, 1))) / mean2(X);   % fine-detail amount, divided by mean brightness
fprintf('hp reference      : %.4f\n', hp(max(gt, [], 3)));      % target value
fprintf('hp old R_start    : %.4f\n', hp(max(R_old, [], 3)));   % before this change
fprintf('hp new R_start    : %.4f\n', hp(max(R_start, [], 3))); % after: should move toward the reference, not far above it
fprintf('hp new L_start    : %.4f\n', hp(L_start));             % should now be lower than before (detail moved to R_start)
fprintf('mean |R_start*L_start - I| : %.4f\n', mean(abs(R_start .* L_start - I), 'all'));  % bookkeeping check; near 0 (clipping makes it not exact)
fprintf('share of black pixels (L0<1e-4): %.4f\n', mean(L0(:) < eps_div));                  % the pending black-pixel check

imwrite(R_start, 'R_start_v2.png');                % save the new brightened image
imwrite(L_start, 'L_start_v2.png');                % save the new illumination map
figure; imshow([R_old, R_start]); title('left: old R_start, right: new R_start');   % compare by eye: look at grain in dark areas
